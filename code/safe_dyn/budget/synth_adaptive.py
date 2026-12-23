"""Does hub-first inflate sigma_theta when M4 is the truth? (ideas/spec-synthetic-ignorability-2026-12-15.md)

Synthetic truth per replicate s (0, 1): real households, covariates z_i and castes c_i; parameters from Run 3's 20% random
M4-NUTS fit, rep 0 (posterior means of mu, alpha_v, beta, Bfree; sigma* = median sigma_th, tau* = median tau_B); fresh draws
theta_i ~ N(0, sigma*^2) (rng [s, 3001]) and B_v,free = Bfree + tau* eps_v (rng [s, 3001], after theta); then
A_ij ~ Bern(1 - exp(-lambda_ij)) with log lambda_ij = alpha_v + beta.(z_i + z_j) + B_v[c_i, c_j] + theta_i + theta_j (m4.model_fn),
rng [s, v, 3002] per village.

The synthetic network replaces the real one only through survey_share.village (the one place SSurvey reads A); the observed
mechanism (seen households, observed pairs = pairs with an interviewed endpoint, m4.data) is unchanged. Selection uses
m4_worlds on the observed survey only. Survey permutations and seeds use rep = s.

Rounds as m4_adaptive (5% start, +2.5% to 20%; hub-first = top un-interviewed by m4_worlds Ek, rng [v, s, 14, 1, k]).
Fits (m4_adaptive.fit_nuts, m4.py full settings), seeds 2000 + 100 s + 10 k + ri (ri: random 0, hub-first 1):
round 0 (shared), hub-first rounds 1-6, random rounds 2, 4, 6 -> 10 per replicate.

python synth_adaptive.py truth <s>                 synthetic networks -> results/synth_adaptive/truth_s<s>.npz/.json (+ sanity print)
python synth_adaptive.py gate                      real network swapped back in: round-0 and hub-first round-1 picks vs m4_adaptive rep 0
python synth_adaptive.py chain <rule> <s>          fits for one chain (hub-first includes round 0)
python synth_adaptive.py partb [workers]           Part B scoring at 10% / 20% checkpoints -> jobs.jsonl
python synth_adaptive.py summary"""
import os, sys, json, time
from multiprocessing import get_context
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m4  # noqa: E402
from m4 import m4_worlds, NF  # noqa: E402
from m3 import Bfull  # noqa: E402
import survey_share  # noqa: E402
from survey_share import SSurvey  # noqa: E402
from m4_adaptive import fit_nuts  # noqa: E402
from m4_fill import fd_path, nuts_path  # noqa: E402
from adaptive import TARGETS, CHECK, size  # noqa: E402
from run_budget import draws, NPLAN_OR  # noqa: E402
from common import live_edges, greedy  # noqa: E402
from vmodel import village as real_village, kappa  # noqa: E402
from run3 import all_villages  # noqa: E402

OUT = os.path.join(HERE, "results", "synth_adaptive")
RULES = ["random", "hub-first"]
RANDOM_FITS = (2, 4, 6)
_SYN = {}
_CUR = [None]


def use_synthetic(s):
    """Point survey_share.village at replicate s's synthetic networks (castes as the real ones)."""
    z = np.load(os.path.join(OUT, f"truth_s{s}.npz"))
    for v in all_villages():
        n = len(real_village(v)[0])
        iu = np.triu_indices(n, 1)
        A = np.zeros((n, n), np.int64); A[iu] = z[f"a_{v}"]; A = A + A.T
        _SYN[v] = A
    _CUR[0] = s
    survey_share.village = lambda v: (_SYN[v], real_village(v)[1])


def tri(A):
    A = A.astype(float)
    return float(np.trace(A @ A @ A) / 6)


# ---------------- synthetic truth ----------------
def make_truth(s):
    os.makedirs(OUT, exist_ok=True)
    f = np.load(nuts_path(0.20, 0))
    vs = all_villages(); assert list(f["villages"]) == vs
    mean = lambda k: f[k + "_all"].mean(0) if k + "_all" in f.files else f[k].mean(0)
    mu, alpha, beta, Bfree = float(mean("mu")), mean("alpha"), mean("beta"), mean("Bfree")
    sig, tau = float(np.median(f["sigma_th_all"] if "sigma_th_all" in f.files else f["sigma_th"])), \
        float(np.median(f["tau_B_all"] if "tau_B_all" in f.files else f["tau_B"]))
    off = f["off"]; NT = int(off[-1])
    rng = np.random.default_rng([s, 3001])
    theta = rng.normal(0.0, sig, NT)
    eps = rng.normal(0.0, 1.0, (len(vs), NF))
    Bv = Bfree[None, :] + tau * eps
    save, san = {}, {}
    for j, v in enumerate(vs):
        S = SSurvey(v, 0, 0.05)                        # real network: used only for z, c, pair indices (Xp, cp, iu)
        assert S.n == int(off[j + 1] - off[j])
        i, k = S.iu
        th = theta[int(off[j]):int(off[j + 1])]
        eta = alpha[j] + S.Xp @ beta + Bfull(Bv[j])[S.cp] + th[i] + th[k]
        a = np.random.default_rng([s, v, 3002]).random(len(eta)) < -np.expm1(-np.exp(eta))
        save[f"a_{v}"] = a
        A = np.zeros((S.n, S.n), np.int64); A[S.iu] = a; A = A + A.T
        R = S.A
        san[str(v)] = dict(n=S.n, deg_mean=[float(R.sum(1).mean()), float(A.sum(1).mean())], deg_sd=[float(R.sum(1).std()), float(A.sum(1).std())],
                           tri=[tri(R), tri(A)], kappa=[float(kappa(R)), float(kappa(A))])
    real_sd = dict(theta_sd=float(theta.std()), Bv_dev_sd=float((Bv - Bfree[None, :]).std()),
                   theta_sd_per_village_mean=float(np.mean([theta[int(off[j]):int(off[j + 1])].std() for j in range(len(vs))])))
    np.savez_compressed(os.path.join(OUT, f"truth_s{s}.npz"), villages=np.array(vs), theta=theta, Bv_free=Bv, off=off, **save)
    js = dict(s=s, source="Run 3 fit_full_rep0 (20% random M4-NUTS)", mu=mu, alpha=alpha.tolist(), beta=beta.tolist(), Bfree=Bfree.tolist(),
              sigma_star=sig, tau_star=tau, realised=real_sd, sanity=san)
    json.dump(js, open(os.path.join(OUT, f"truth_s{s}.json"), "w"), indent=1)
    g = lambda q, w: np.mean([x[q][w] for x in san.values()])
    print(json.dumps(dict(s=s, sigma_star=sig, tau_star=tau, realised=real_sd,
                          mean_over_villages=dict(deg_mean_real=g("deg_mean", 0), deg_mean_syn=g("deg_mean", 1), deg_sd_real=g("deg_sd", 0),
                                                  deg_sd_syn=g("deg_sd", 1), tri_real=g("tri", 0), tri_syn=g("tri", 1),
                                                  kappa_real=g("kappa", 0), kappa_syn=g("kappa", 1)))), flush=True)


# ---------------- selection (copy of m4_adaptive.chain's loop; gated against it on the real network) ----------------
def select(rule, s, k, seen, z, vs):
    ri = RULES.index(rule)
    out = {}
    for j, v in enumerate(vs):
        n = len(real_village(v)[0])
        b = size(TARGETS[k], n) - len(seen[v])
        sset = set(seen[v])
        if rule == "random":
            perm = np.random.default_rng([v, s, 2031]).permutation(n)
            new = [int(i) for i in perm[len(seen[v]):len(seen[v]) + b]]
        else:
            S = SSurvey(v, s, None, seen=seen[v])
            _, Ek, _ = m4_worlds(S, z, j, "full", np.random.default_rng([v, s, 14, ri, k]))
            new = [int(i) for i in np.argsort(-Ek, kind="stable") if i not in sset][:b]
        assert len(new) == b and len(set(new)) == b and not (set(new) & sset), (rule, v, k)
        out[v] = new
    return out


def zload(p):
    z = np.load(p)
    return {q: z[q] for q in ("alpha", "Bv_free", "beta", "theta", "off", "villages")}


def gate():
    """Real network (no patch): round-0 seen and hub-first round-1 picks from m4_fill's 5% fit equal m4_adaptive rep 0's."""
    vs = all_villages()
    ch = json.load(open(os.path.join(HERE, "results", "m4_adaptive", "chain_hub-first_rep0.json")))
    seen = {v: [int(i) for i in np.flatnonzero(SSurvey(v, 0, 0.05).seen)] for v in vs}
    r0 = all(ch["seen"][str(v)][:len(seen[v])] == seen[v] for v in vs)
    new = select("hub-first", 0, 1, seen, zload(nuts_path(0.05, 0)), vs)
    r1 = [v for v in vs if new[v] != ch["added"][f"{v}|1"]]
    new_r = select("random", 0, 1, seen, None, vs)
    chr_ = json.load(open(os.path.join(HERE, "results", "m4_adaptive", "chain_random_rep0.json")))
    rr = [v for v in vs if new_r[v] != chr_["added"][f"{v}|1"]]
    out = dict(round0_seen_equal=r0, hub_round1_mismatch=r1, random_round1_mismatch=rr, passed=bool(r0 and not r1 and not rr))
    json.dump(out, open(os.path.join(OUT, "gate_real.json"), "w"), indent=1)
    print(json.dumps(out), flush=True)


def fpath(s, rule, k):
    return os.path.join(OUT, f"s{s}", "fit_r0.npz" if k == 0 else f"fit_{rule}_r{k}.npz")


def truth_hash(s):
    import hashlib
    return hashlib.sha1(open(os.path.join(OUT, f"truth_s{s}.npz"), "rb").read()).hexdigest()[:16]


def done_fit(p, n_seen, th):
    """Resume only from a finished fit (json written after npz) on the same seen count and the same synthetic truth."""
    q = p.replace(".npz", ".json")
    if not os.path.exists(q):
        return False
    js = json.load(open(q))
    return js.get("n_seen") == n_seen and js.get("truth_hash") == th


def chain(rule, s):
    use_synthetic(s)
    os.makedirs(os.path.join(OUT, f"s{s}"), exist_ok=True)
    ri = RULES.index(rule)
    vs = all_villages()
    seen = {v: [int(i) for i in np.flatnonzero(SSurvey(v, s, 0.05).seen)] for v in vs}
    log = dict(rule=rule, s=s, fits={}, fit_sec={}, added={})
    th = truth_hash(s)

    def fit(k):
        p = fpath(s, rule, k)
        ns = sum(len(x) for x in seen.values())
        if done_fit(p, ns, th):
            print(rule, s, f"r{k}", "resumed", flush=True); return
        t = time.time()
        log["fits"][f"r{k}"] = fit_nuts([SSurvey(v, s, None, seen=seen[v]) for v in vs], p, 2000 + 100 * s + 10 * k + (0 if k == 0 else ri))
        q = p.replace(".npz", ".json"); js = json.load(open(q)); js["truth_hash"] = th; json.dump(js, open(q, "w"), indent=1)
        log["fit_sec"][f"r{k}"] = time.time() - t
        print(rule, s, f"r{k}", json.dumps(log["fits"][f"r{k}"]), f"{log['fit_sec'][f'r{k}']:.0f}s", flush=True)   # no tau / sigma

    if rule == "hub-first":
        fit(0)
    for k in range(1, len(TARGETS)):
        z = zload(fpath(s, rule, k - 1)) if rule == "hub-first" else None
        new = select(rule, s, k, seen, z, vs)
        for v in vs:
            log["added"][f"{v}|{k}"] = new[v]; seen[v] = seen[v] + new[v]
        if rule == "hub-first" or k in RANDOM_FITS:
            fit(k)
        json.dump(dict(log, seen={str(v): seen[v] for v in vs}), open(os.path.join(OUT, f"s{s}", f"chain_{rule}.json"), "w"))
    print("chain done", rule, s, flush=True)


# ---------------- Part B: scoring on the synthetic networks ----------------
_CH = {}


def partb_job(args):
    v, s = args[:2]
    t0 = time.time()
    if _CUR[0] != s:
        use_synthetic(s)
    vs = all_villages(); j = vs.index(v)
    n = len(real_village(v)[0])
    for rule in RULES:
        if (rule, s) not in _CH:
            _CH[(rule, s)] = json.load(open(os.path.join(OUT, f"s{s}", f"chain_{rule}.json")))["seen"]
    S20 = SSurvey(v, s, None, seen=_CH[("random", s)][str(v)][:size(0.20, n)])
    A = S20.A
    assert A is _SYN[v]
    p = 1.0 / (kappa(A) - 1)
    ns = max(2, int(round(0.03 * n))); kmax = int(np.ceil(0.15 * n)); ncand = max(40, 2 * kmax); thr = 0.25 * n
    res = dict(v=v, s=s, n=n, cp={}, sec={})
    t = time.time()
    Uo, So = draws(n, NPLAN_OR, ns, np.random.default_rng([v, s, 10, 3]))
    o = [int(i) for i in greedy(live_edges(A[None].astype(float), Uo, p), So, n, [int(i) for i in np.argsort(-A.sum(1))[:ncand]], kmax, thr, "mean")[-1]]
    res["sec"]["oracle"] = time.time() - t
    for k, (lab, wt) in CHECK.items():
        if lab == "15":
            continue
        for rule in RULES:
            seen = _CH[(rule, s)][str(v)][:size(TARGETS[k], n)]
            assert len(seen) == size(TARGETS[k], n)
            S = SSurvey(v, s, None, seen=seen)
            z = zload(fpath(s, rule, k))
            t = time.time()
            W, Ek, _ = m4_worlds(S, z, j, "full", np.random.default_rng([v, s, 13, wt]))
            fd, order = fd_path(S, W, Ek, v, s)
            res["cp"].setdefault(lab, {})[rule] = dict(seen=seen, **fd)
            res["sec"][f"{lab}|{rule}"] = time.time() - t
            if "oracle" not in res:
                # oracle scored with fd_path's scoring draws (same Us, Ss as the plans)
                from run_budget import NSCORE
                from common import cascade_sizes
                Us, Ss = draws(n, NSCORE, ns, np.random.default_rng([v, s, 10, 2]))
                LEt = live_edges(A[None].astype(float), Us, p)
                res["oracle"] = dict(order=o, scores={str(K): float(cascade_sizes(LEt, Ss, n, o[:K]).mean()) for K in fd["Ks"]})
                res["empty"] = fd["empty"]
    res["t"] = time.time() - t0
    print(f"v{v} s{s} n{n} {res['t']:.0f}s", flush=True)
    return res


# ---------------- summary ----------------
def summary():
    from summ_budget import vboot
    assert os.path.exists(os.path.join(OUT, "prereg.json")), "file prereg.json before the summary (sigma / scores)"
    out = dict(sigma={}, tau={}, G={}, truth={})
    for s in (0, 1):
        tj = json.load(open(os.path.join(OUT, f"truth_s{s}.json")))
        out["truth"][str(s)] = dict(sigma_star=tj["sigma_star"], tau_star=tj["tau_star"], realised=tj["realised"])
        for rule in RULES:
            for k in range(0, len(TARGETS)):
                p = fpath(s, rule, k)
                if not os.path.exists(p.replace(".npz", ".json")):
                    continue
                z = np.load(p); js = json.load(open(p.replace(".npz", ".json")))
                sa = z["sigma_th_all"]; ta = z["tau_B_all"]
                key = f"s{s}|{'shared' if k == 0 else rule}|r{k}"
                out["sigma"][key] = dict(median=float(np.median(sa)), q05=float(np.quantile(sa, 0.05)), q95=float(np.quantile(sa, 0.95)),
                                         diag_pass=js["diag"]["pass"], divergences=js["nuts"]["divergences"])
                out["tau"][key] = dict(median=float(np.median(ta)), q05=float(np.quantile(ta, 0.05)), q95=float(np.quantile(ta, 0.95)))
    gap = {s: out["sigma"][f"s{s}|hub-first|r6"]["median"] - out["sigma"][f"s{s}|random|r6"]["median"] for s in (0, 1)}
    out["G"]["gap"] = gap
    out["G"]["G1"] = dict(holds=bool(all(abs(g) < 0.10 for g in gap.values())))
    out["G"]["G2"] = dict(holds=bool(any(g >= 0.15 for g in gap.values())))
    cov = {}
    for s in (0, 1):
        tsd = out["truth"][str(s)]["realised"]["theta_sd"]
        for rule in RULES:
            x = out["sigma"][f"s{s}|{rule}|r6"]
            cov[f"s{s}|{rule}"] = bool(x["q05"] <= tsd <= x["q95"])
    out["G"]["G3"] = dict(covered=cov, holds=bool(all(cov.values())))
    pj = os.path.join(OUT, "jobs.jsonl")
    if os.path.exists(pj):
        rows = [json.loads(l) for l in open(pj)]
        base = [dict(v=r["v"], s=r["s"]) for r in rows]
        R = {(r["v"], r["s"]): r for r in rows}

        def reg(x, rule, lab, bi):
            r = R[(x["v"], x["s"])]
            K = str(r["cp"][lab][rule]["Ks"][bi]); lo = r["oracle"]["scores"][K]; den = r["empty"] - lo
            return None if den <= 0 else (r["cp"][lab][rule]["scores"][K] - lo) / den
        mci = lambda f: (lambda vals: dict(mean=float(np.mean(vals)), se=vboot(base, f), n=len(vals)))([y for y in map(f, base) if y is not None])
        out["regret"], out["diff"] = {}, {}
        for lab in ("10", "20"):
            for bi, b in ((0, 5), (1, 10)):
                for rule in RULES:
                    out["regret"][f"{lab}|b{b}|{rule}"] = mci(lambda x, r=rule, l=lab, i=bi: reg(x, r, l, i))
                out["diff"][f"{lab}|b{b}|random-hub"] = mci(lambda x, l=lab, i=bi: (lambda a, c: None if a is None or c is None else a - c)(reg(x, "random", l, i), reg(x, "hub-first", l, i)))
        d = out["diff"]["20|b5|random-hub"]
        out["G"]["G4"] = dict(diff=d, holds=bool(d["mean"] > 2 * d["se"]))
    out["verdicts"] = {}
    for k in ("G1", "G2", "G3", "G4"):
        if k in out["G"]:
            out["verdicts"][k] = "SUPPORTED" if out["G"][k]["holds"] else "NOT SUPPORTED"
    if not out["G"]["G1"]["holds"] and not out["G"]["G2"]["holds"]:
        if any(g <= -0.10 for g in gap.values()):
            out["verdicts"]["G1/G2"] = "NEITHER: hub-first deflates sigma (gap <= -0.10 in some replicate)"
        else:
            out["verdicts"]["G1/G2"] = "MIXED (no gap >= 0.15; some |gap| in [0.10, 0.15))"
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    for blk in ("sigma", "tau"):
        for k, x in out[blk].items():
            print(blk, k, {q: round(val, 3) if isinstance(val, float) else val for q, val in x.items()})
    for blk in ("regret", "diff"):
        for k, x in out.get(blk, {}).items():
            print(blk, k, f"{x['mean']:.3f} ({x['se']:.3f}) n{x['n']}")
    print(json.dumps(out["G"]), out["verdicts"])


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    c = sys.argv[1]
    if c == "truth":
        make_truth(int(sys.argv[2]))
    elif c == "gate":
        gate()
    elif c == "chain":
        chain(sys.argv[2], int(sys.argv[3]))
    elif c == "summary":
        summary()
    elif c == "partb":
        w = int(sys.argv[2]) if len(sys.argv) > 2 else 8
        pp = os.path.join(OUT, "jobs.jsonl")
        done = {(r["v"], r["s"]) for r in map(json.loads, open(pp))} if os.path.exists(pp) else set()
        jobs = sorted([(v, s) for s in (0, 1) for v in all_villages() if (v, s) not in done], key=lambda x: (x[1], -len(real_village(x[0])[0])))
        with get_context("fork").Pool(w) as pool:
            for r in pool.imap_unordered(partb_job, jobs):
                with open(pp, "a") as fh:
                    fh.write(json.dumps(r) + "\n")
        with open(os.path.join(OUT, "partb.log"), "a") as fh:
            fh.write("finished\n")
