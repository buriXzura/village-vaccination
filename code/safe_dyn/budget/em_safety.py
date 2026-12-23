"""Safety target with the EM (empirical-Bayes) model of nonbayes_baselines.py, 20% random surveys, R = 1.0 and 1.2.
Networks: hidden ties ~ Bern(1 - exp(-m_i m_j / sum m)), m_i = exp(a_v + w'z_i) u_i; seen ties fixed.
  EM-draw   u_i drawn from its Gamma posterior for each of the 100 networks (EM parameters fixed)
  EM-point  u_i at its posterior mean
Planner, candidates, seeds and scoring are m4_fill.safety_path, so rows pair with the stored M4-NUTS jobs.
python em_safety.py jobs <workers> | pilot | summary"""
import os, sys, json, time
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[_k] = "1"
from multiprocessing import get_context
import numpy as np
import nonbayes_baselines as NB
from m4_fill import safety_path
from run_budget import M
OUT = os.path.join(NB.HERE, "results", "em_safety"); PP = os.path.join(OUT, "jobs.jsonl"); ARMS = ("EM-draw", "EM-point")


def fitted(rep):
    """EM parameters -> per village (m_prior, gamma shape, gamma rate)."""
    S = {v: NB.SSurvey(v, rep, 0.2) for v in NB.VS}; sc, info = NB.em(S); r = info["r"]; out = {}
    for v in NB.VS:
        c, e = NB.base(S[v]); hid = 1 - e
        # score = c + (1-e) mu (r+c)/(r+e mu)  ->  recover mu for non-interviewees; interviewees have no hidden ties
        g = np.where(hid > 0, (sc[v] - c) / np.where(hid > 0, hid, 1), 0.0); mu = np.where(hid > 0, g * r / np.maximum(r + c - g * e, 1e-9), 1.0)
        out[v] = dict(mu=mu.tolist(), shape=(r + c).tolist(), rate=(r + e * mu).tolist(), c=c.tolist())
    return out


def worlds(S, f, arm, rng):
    mu, sh, ra = (np.array(f[q]) for q in ("mu", "shape", "rate")); i, k = S.iu; hid = ~S.sp; W = np.zeros((M, S.n, S.n)); un = ~S.seen
    for q in range(M):
        m = mu * (rng.gamma(sh) / ra if arm == "EM-draw" else sh / ra); tot = m[un].sum() / un.sum() * S.n        # hidden pairs are between non-interviewees
        w = np.zeros(len(i)); w[S.sp] = S.A[S.iu][S.sp]; w[hid] = rng.random(hid.sum()) < -np.expm1(-m[i[hid]] * m[k[hid]] / tot)
        B = np.zeros((S.n, S.n)); B[S.iu] = w; W[q] = B + B.T
    return W


def job(a):
    v, rep, arm, f = a; t = time.time(); S = NB.SSurvey(v, rep, 0.2)
    W = worlds(S, f, arm, np.random.default_rng([v, rep, 2300])); sf = safety_path(S, W, v, rep)
    hid_e = float(np.mean([w.sum() for w in W])); return dict(v=v, rep=rep, arm=arm, safety=sf, ties_world=hid_e, ties_true=float(S.A.sum()), sec=time.time() - t)


def summary():
    import fixed_k_safety as FK
    P = FK.load()
    for r in map(json.loads, open(PP)):
        for R, x in r["safety"].items(): P[(r["arm"], r["v"], r["rep"], R)] = dict(truth=x["truth"], k=x["k"])
    arms = ("EM-draw", "EM-point", "M4-NUTS", "M4-plug", "M3-NUTS", "oracle"); keys = [k for k in sorted({k[1:] for k in P if k[0] == "EM-draw"}) if all((a,) + k in P for a in arms)]
    vs = sorted({k[0] for k in keys}); rng = np.random.default_rng(0); Bt = rng.integers(0, len(vs), (2000, len(vs)))
    def ms(x):
        g = np.array([[y for y, k in zip(x, keys) if k[0] == v] for v in vs], float).mean(1); return round(float(np.mean(x)), 4), round(float(g[Bt].mean(1).std()), 4)
    un = lambda a, key, k: float(P[(a,) + key]["truth"][k - 1] > FK.UNSAFE); K = lambda a, key: P[(a,) + key]["k"]; out = dict(n=len(keys), arms={})
    for a in arms:
        out["arms"][a] = dict(unsafe=ms([un(a, q, K(a, q)) for q in keys]), doses=ms([K(a, q) for q in keys]), minus_M4=ms([un(a, q, K(a, q)) - un("M4-NUTS", q, K("M4-NUTS", q)) for q in keys]),
            placement=ms([un(a, q, K("M4-NUTS", q)) - un("M4-NUTS", q, K("M4-NUTS", q)) for q in keys]), count=ms([un("M4-NUTS", q, K(a, q)) - un("M4-NUTS", q, K("M4-NUTS", q)) for q in keys]))
    J = [json.loads(l) for l in open(PP)]; out["ties_ratio"] = {a: float(np.mean([r["ties_world"] / r["ties_true"] for r in J if r["arm"] == a])) for a in ARMS}
    out["draw_minus_point"] = ms([un("EM-draw", q, K("EM-draw", q)) - un("EM-point", q, K("EM-point", q)) for q in keys])
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "summary": summary(); sys.exit()
    if sys.argv[1] == "pilot":
        F = fitted(0); v = NB.VS[3]; S = NB.SSurvey(v, 0, 0.2)
        for arm in ARMS:
            W = worlds(S, F[v], arm, np.random.default_rng(0)); print(v, arm, "ties world/true", W.sum() / M / S.A.sum(), "seen kept", bool(all((w[S.iu][S.sp] == S.A[S.iu][S.sp]).all() for w in W[:5])), "degree sd", W.sum(2).std(1).mean(), S.A.sum(1).std())
        t = np.array(F[v]["mu"]); print("mu range", t.min(), t.max(), "rates>0", min(F[v]["rate"]) > 0); sys.exit()
    done = {(r["v"], r["rep"], r["arm"]) for r in map(json.loads, open(PP))} if os.path.exists(PP) else set(); F = {r: fitted(r) for r in (0, 1)}
    J = [(v, r, a, F[r][v]) for r in (0, 1) for v in sorted(NB.VS, key=lambda v: -len(F[r][v]["mu"])) for a in ARMS if (v, r, a) not in done]
    with get_context("spawn").Pool(int(sys.argv[2])) as P:
        for r in P.imap_unordered(job, J):
            with open(PP, "a") as fh: fh.write(json.dumps(r) + "\n")
    summary()
