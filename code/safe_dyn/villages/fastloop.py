"""Fast per-village loop (spec: ideas/spec-village-fastloop-2026-11-28.md). No outbreaks.
Shared: 20-village dev set, 3 person+friend surveys per village at f=0.2 (seeds [v, rep, 2026], as run 3),
collapsed Gibbs 1500/500/2 -> 500 samples, metrics M1-M3 per survey + per-household records.
Run: python fastloop.py <idea>     idea in {A, B, B2, C, D, E, G0}"""
import json, os, sys, time
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from vmodel import village, kappa, person_friend_sample, hyper, gibbs_collapsed, rate_matrix  # noqa: E402
from run3 import all_villages, calib, ORIG10  # noqa: E402
from v1a import Village, gibbs_v1a, gibbs_attr, gibbs_closure  # noqa: E402
from attrs import centred, glm_offset, COLS  # noqa: E402

OUT = os.path.join(HERE, "results", "fastloop")
REPS, F = 3, 0.2
N_IT, BURN, THIN = 1500, 500, 2


def _has(v):
    try:
        village(v); return True
    except Exception:
        return False


def dev_set():
    others = [v for v in all_villages() if v not in ORIG10]
    extra = sorted(int(x) for x in np.random.default_rng(2026).choice(others, 10, replace=False))
    return ORIG10 + extra


def cal(s, t):
    """Same summary as run3.calib for one quantity: samples s, truth t."""
    s = np.array(s)
    return dict(truth=float(t), mean=float(s.mean()), sd=float(s.std()),
                pit=float((np.sum(s < t) + 0.5 * np.sum(s == t)) / len(s)),
                in80=bool(np.quantile(s, 0.1) <= t <= np.quantile(s, 0.9)),
                in95=bool(np.quantile(s, 0.025) <= t <= np.quantile(s, 0.975)))


def conamed(AS, seen):
    """c_ij = number of interviewees with a seen tie to both i and j."""
    S = AS[:, seen]
    C = S @ S.T
    np.fill_diagonal(C, 0)
    return C


def metrics(A, O, seen, z, TH, BB, rng, Aobs=None, U=None, F=None):
    """M1-M3 for one survey. A = true network (truth only); Aobs = observed ties (default A), used on O.
    U (S, q), F (q, n, n): closure term, lambda_ij *= exp(sum_k U[s,k] F[k]_ij) (idea E). Returns (per-survey, per-household)."""
    n = len(A)
    Aobs = A if Aobs is None else Aobs
    AS = np.where(O, Aobs, 0).astype(float)
    Cn = conamed(AS, seen)
    H = ~O & ~np.eye(n, dtype=bool)
    iu = np.triu_indices(n, 1)
    hu = H[iu]
    y = A[iu][hu].astype(float)
    k_true = A.sum(1).astype(float)
    md, kp, lam_h_rows, pbar = [], [], [], np.zeros(hu.sum())
    cn = Cn[iu][hu] > 0
    mdp, pc_co, pc_other = [], [], []
    prng = np.random.default_rng(rng.integers(2 ** 32))
    for s_, (th, B) in enumerate(zip(TH, BB)):
        L = rate_matrix(th, B, z) * H
        if U is not None:
            L = L * np.exp(np.tensordot(U[s_], F, 1))
        lr = L.sum(1)
        Lu = L[iu][hu]
        mdp.append((AS.sum() + 2 * prng.poisson(Lu.sum())) / n)       # M1 fix: one Poisson draw of hidden ties
        Pu = -np.expm1(-Lu)
        pc_co.append(Pu[cn].sum()); pc_other.append(Pu[~cn].sum())
        lam_h_rows.append(lr)
        Eki = AS.sum(1) + lr
        md.append(Eki.mean()); kp.append((Eki ** 2 + lr).mean() / Eki.mean())
        pbar += Pu
    pbar /= len(TH)
    pbar = np.clip(pbar, 1e-12, 1 - 1e-12)
    ll = float(np.sum(y * np.log(pbar) + (1 - y) * np.log1p(-pbar)))
    LR = np.array(lam_h_rows)                                   # (S, n) hidden expected degree
    Ek = AS.sum(1)[None] + LR
    pred = AS.sum(1)[None] + rng.poisson(LR)                    # posterior predictive degree
    q10, q90 = np.quantile(pred, 0.1, axis=0), np.quantile(pred, 0.9, axis=0)
    ni = ~seen
    in80_hh = (q10 <= k_true) & (k_true <= q90)
    md = np.array(md)
    surv = dict(meandeg=cal(md, k_true.mean()), meandeg_pred=cal(mdp, k_true.mean()), kappa_P=cal(kp, kappa(A)),
                conamed=dict(share_hidden_pairs=float(cn.mean()), true_ties=int(y[cn].sum()), pred_ties=float(np.mean(pc_co)),
                             other_true_ties=int(y[~cn].sum()), other_pred_ties=float(np.mean(pc_other))),
                log_ratio=float(np.log(k_true.mean() / md.mean())), post_sd_log=float(np.log(md).std()),
                heldout_ll=ll, n_hidden_pairs=int(hu.sum()), ll_per1000=1000 * ll / hu.sum(),
                m3_spearman=float(spearmanr(Ek.mean(0)[ni], k_true[ni])[0]), m3_cov80=float(in80_hh[ni].mean()),
                n_noninterviewed=int(ni.sum()))
    hh = dict(seen=seen.astype(int).tolist(), k_true=k_true.astype(int).tolist(), Ek_mean=Ek.mean(0).round(3).tolist(),
              pred_q10=q10.tolist(), pred_q90=q90.tolist(), in80=in80_hh.astype(int).tolist(),
              named_by=(AS[:, seen] > 0).sum(1).astype(int).tolist())
    return surv, hh


def fit_v0(A, O, z, hp, v, rep):
    return gibbs_collapsed(A, O, z, hp, N_IT, BURN, THIN, np.random.default_rng([v, rep, 7]))   # same seed as run 3


def fit_A(v, rep):
    """Idea A: v0 with log a ~ N(log 5, 1) for this village alone (slice step per sweep, no clip)."""
    x = Village(v, rep, F)
    g = gibbs_v1a([x], N_IT, BURN, THIN, np.random.default_rng([v, rep, 31]), a0=5.0)
    return g["th"][v], g["B"][v], g["loga"]


def random_sample(A, f, rng):
    """C-rand: f*n households uniformly at random, no friend step."""
    n = len(A)
    seen = np.zeros(n, bool)
    seen[rng.choice(n, int(round(f * n)), replace=False)] = True
    O = seen[:, None] | seen[None, :]
    np.fill_diagonal(O, False)
    return seen, O


def design_diag(A, O, seen, Aobs=None):
    """C's M4: share of the true top-10% by degree that are interviewed or named; interviewee mean degree / village mean
    (= r0+'s density estimate / truth, since r0+ sets total ties to n * mean interviewee degree / 2)."""
    Aobs = A if Aobs is None else Aobs
    k = A.sum(1)
    top = k >= np.quantile(k, 0.9)
    named = (np.where(O, Aobs, 0)[:, seen] > 0).any(1)
    return dict(top10_seen_or_named=float((seen | named)[top].mean()), top10_interviewed=float(seen[top].mean()),
                interviewee_deg_ratio=float(Aobs[seen].sum(1).mean() / k.mean()))


def capped_report(A, seen, K, rng):
    """D: each interviewee reports at most K of its ties, chosen at random. Returns Aobs, capped mask."""
    n = len(A)
    Aobs = np.zeros_like(A)
    capped = np.zeros(n, bool)
    for i in np.flatnonzero(seen):
        t = np.flatnonzero(A[i])
        if len(t) > K:
            t = rng.choice(t, K, replace=False); capped[i] = True
        Aobs[i, t] = Aobs[t, i] = 1
    return Aobs, capped


def run(idea):
    d = os.path.join(OUT, idea)
    os.makedirs(d, exist_ok=True)
    if idea == "G0":                                # round 3: B and B' rerun (same seeds) into G0/, adding meandeg_pred
        idea = "B"
    vs = dev_set()
    json.dump(vs, open(os.path.join(OUT, "dev_set.json"), "w"))
    fs, fh = open(os.path.join(d, "surveys.jsonl"), "w"), open(os.path.join(d, "households.jsonl"), "w")
    if idea == "B":
        bfix, bse, nglm = glm_offset([v for v in range(1, 78) if v not in vs and _has(v)])
        json.dump(dict(cols=COLS, beta=bfix.tolist(), se=bse.tolist(), n_households=nglm), open(os.path.join(d, "bprime_beta.json"), "w"), indent=1)
    r3 = {(r["v"], r["rep"]): r["calib"]["r3"] for r in map(json.loads, open(os.path.join(HERE, "results", "run3", "main", "partial.jsonl")))
          if r["R"] == 1.0}
    for v in vs:
        A, z = village(v)
        for rep in range(REPS):
            t0 = time.time()
            seen, O = person_friend_sample(A, F, np.random.default_rng([v, rep, 2026]))
            hp = hyper(A, seen, O)
            TH0, BB0 = fit_v0(A, O, z, hp, v, rep)
            s0, h0 = metrics(A, O, seen, z, TH0, BB0, np.random.default_rng([v, rep, 40]))
            # reproduction check against run 3's stored r3 calibration
            s0["matches_run3"] = abs(s0["meandeg"]["mean"] - r3[(v, rep)]["meandeg"]["mean"]) < 1e-9
            rec = dict(v=v, rep=rep, n=len(A), ahat=hp["a"], ahat_clipped=hp["a"] >= 20.0, v0=s0)
            hrec = dict(v=v, rep=rep, v0=h0)
            if idea == "A":
                TH, BB, loga = fit_A(v, rep)
                s1, h1 = metrics(A, O, seen, z, TH, BB, np.random.default_rng([v, rep, 41]))
                a = np.exp(loga)
                lo, hi = np.quantile(a, [0.025, 0.975])
                s1["a_post"] = dict(mean=float(a.mean()), median=float(np.median(a)), ci95=[float(lo), float(hi)],
                                    contains_ahat=bool(lo <= hp["a"] <= hi))
                rec["A"], hrec["A"] = s1, h1
            if idea == "B":
                X = centred(v)
                for name, bf, sd in (("B", None, 33), ("Bp", bfix, 34)):
                    THb, BBb, BE = gibbs_attr(A, O, z, hp, X, N_IT, BURN, THIN, np.random.default_rng([v, rep, sd]), beta_fixed=bf)
                    s1, h1 = metrics(A, O, seen, z, THb, BBb, np.random.default_rng([v, rep, 44]))
                    if bf is None:
                        lo, hi = np.quantile(BE, [0.025, 0.975], axis=0)
                        s1["beta"] = dict(mean=BE.mean(0).tolist(), sd=BE.std(0).tolist(), ci95=[lo.tolist(), hi.tolist()],
                                          covers0=((lo <= 0) & (0 <= hi)).tolist())
                    rec[name], hrec[name] = s1, h1
            if idea == "B2":
                X = centred(v)[:, :4]                       # drop number of surveyed members (C7 artefact)
                THb, BBb, BE = gibbs_attr(A, O, z, hp, X, N_IT, BURN, THIN, np.random.default_rng([v, rep, 38]))
                s1, h1 = metrics(A, O, seen, z, THb, BBb, np.random.default_rng([v, rep, 46]))
                lo, hi = np.quantile(BE, [0.025, 0.975], axis=0)
                s1["beta"] = dict(cols=COLS[:4], mean=BE.mean(0).tolist(), sd=BE.std(0).tolist(), ci95=[lo.tolist(), hi.tolist()],
                                  covers0=((lo <= 0) & (0 <= hi)).tolist())
                rec["B2"], hrec["B2"] = s1, h1
            if idea == "E":
                AS = np.where(O, A, 0).astype(float)
                Cn = conamed(AS, seen)
                same = (z[:, None] == z[None, :]).astype(float)
                feats = {"E": Cn[None], "E1": np.minimum(Cn, 1)[None], "E2": np.stack([Cn * same, Cn * (1 - same)])}
                rec["conamed_seen_pairs"] = int(((Cn > 0) & O).sum() // 2)
                for name, Fk in feats.items():
                    sd = {"E": 35, "E1": 36, "E2": 37}[name]
                    THe, BBe, UU = gibbs_closure(A, O, z, hp, Fk, N_IT, BURN, THIN, np.random.default_rng([v, rep, sd]))
                    s1, h1 = metrics(A, O, seen, z, THe, BBe, np.random.default_rng([v, rep, 45]), U=UU, F=Fk)
                    g = np.exp(UU)
                    lo, hi = np.quantile(g, [0.025, 0.975], axis=0)
                    s1["g"] = dict(mean=g.mean(0).tolist(), median=np.median(g, 0).tolist(), ci95=[lo.tolist(), hi.tolist()])
                    rec[name], hrec[name] = s1, h1
            if idea == "C":
                rec["v0"]["design"] = design_diag(A, O, seen)
                sr, Or = random_sample(A, F, np.random.default_rng([v, rep, 2027]))
                hpr = hyper(A, sr, Or)
                THr, BBr = gibbs_collapsed(A, Or, z, hpr, N_IT, BURN, THIN, np.random.default_rng([v, rep, 7]))
                s1, h1 = metrics(A, Or, sr, z, THr, BBr, np.random.default_rng([v, rep, 42]))
                s1["design"], s1["ahat"] = design_diag(A, Or, sr), hpr["a"]
                rec["C_rand"], hrec["C_rand"] = s1, h1
            if idea == "D":
                Aobs, capped = capped_report(A, seen, 5, np.random.default_rng([v, rep, 2028]))
                U = seen & ~capped
                Oaw = O & ((Aobs > 0) | U[:, None] | U[None, :])
                rec["share_capped"] = float(capped[seen].mean())
                for name, OO in (("D_naive", O), ("D_aware", Oaw)):
                    hpd = hyper(Aobs, seen, OO)
                    THd, BBd = gibbs_collapsed(Aobs, OO, z, hpd, N_IT, BURN, THIN, np.random.default_rng([v, rep, 7]))
                    s1, h1 = metrics(A, OO, seen, z, THd, BBd, np.random.default_rng([v, rep, 43]), Aobs=Aobs)
                    s1["ahat"] = hpd["a"]
                    h1["capped"] = capped.astype(int).tolist()
                    rec[name], hrec[name] = s1, h1
            rec["t"] = time.time() - t0
            fs.write(json.dumps(rec) + "\n"); fs.flush()
            fh.write(json.dumps(hrec) + "\n"); fh.flush()
            print(f"v{v} rep{rep} ahat {hp['a']:.1f} {rec['t']:.0f}s", flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
