"""Village run 3 (spec: ideas/spec-village-run3-2026-11-27.md).
Arms r0, r0p (cheap fix), r2, r3 (Gibbs, 500 samples), vi, vic, oracle; 1000 plan draws; NDR independent
replications of plan+eval draws; fixed-budget truth at k=3,5,8; CAVI iterations + ELBO; calibration (PIT) of
expected mean degree and kappa under r3 and vic.
Pre-registration: results/run3/preregistration.json.
Run: python run3.py <stage> [workers]   stage in {main, fsweep}"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cascade"))
from common import make_draws, live_edges, cascade_sizes, greedy  # noqa: E402
from vmodel import (village, kappa, person_friend_sample, hyper, gibbs_collapsed, worlds,  # noqa: E402
                    cavi_fixed, vi_worlds, rate_matrix)

ORIG10 = [2, 7, 16, 31, 32, 38, 48, 52, 60, 77]
RS, REPS = [1.0, 1.2], 3
DELTA, TOL, KMAX, NCAND = 0.1, 0.02, 15, 20
R_PLAN, R_EVAL, M, NPOST = 1000, 1000, 100, 500
ARMS = ["r0", "r0p", "r2", "r3", "vi", "vic", "oracle"]
FIXED_K = [3, 5, 8]
OUT = os.path.join(HERE, "results", "run3")


def all_villages():
    vs = []
    for v in range(1, 78):
        try:
            A, _ = village(v)
        except Exception:
            continue
        if len(A) >= 60:
            vs.append(v)
    return vs


def r0p_world(A, O, seen, p):
    """Cheap fix: every hidden pair gets the same tie probability pi, so that expected total ties equal
    n * (mean interviewee degree) / 2. One fractional-weight network, live prob 1 - exp(-p pi)."""
    n = len(A)
    AS = np.where(O, A, 0).astype(float)
    H = ~O & ~np.eye(n, dtype=bool)
    m = A[seen].sum(1).mean()
    pi = float(np.clip((n * m / 2 - AS.sum() / 2) / (H.sum() / 2), 0, 1))
    W = AS.copy()
    W[H] = p * pi / -np.log1p(-p)
    return W[None], pi


def calib(A, O, z, TH, BB):
    """Per posterior sample: expected mean degree and expected kappa from lambda (seen ties + hidden lambda).
    kappa_noP: no Poisson noise (spec). kappa_P: adds the Poisson variance sum_H lambda to E[k_i^2]."""
    n = len(A)
    AS = np.where(O, A, 0).astype(float)
    H = ~O & ~np.eye(n, dtype=bool)
    md, kn, kp = [], [], []
    for th, B in zip(TH, BB):
        lh = rate_matrix(th, B, z) * H
        Ek = AS.sum(1) + lh.sum(1)
        md.append(Ek.mean()); kn.append((Ek ** 2).mean() / Ek.mean()); kp.append((Ek ** 2 + lh.sum(1)).mean() / Ek.mean())
    k = A.sum(1).astype(float)
    truth = dict(meandeg=k.mean(), kappa=kappa(A))
    out = {}
    for name, s, t in [("meandeg", md, truth["meandeg"]), ("kappa_noP", kn, truth["kappa"]), ("kappa_P", kp, truth["kappa"])]:
        s = np.array(s)
        pit = float((np.sum(s < t) + 0.5 * np.sum(s == t)) / len(s))
        out[name] = dict(truth=float(t), mean=float(s.mean()), sd=float(s.std()), pit=pit,
                         in80=bool(np.quantile(s, 0.1) <= t <= np.quantile(s, 0.9)),
                         in95=bool(np.quantile(s, 0.025) <= t <= np.quantile(s, 0.975)))
    return out


def q_samples(fit, z, S, rng):
    K = z.max() + 1
    ku = np.triu_indices(K)
    TH = rng.gamma(fit["al"], 1.0 / fit["be"], size=(S, len(fit["al"])))
    Bu = rng.gamma(fit["sB"][ku], 1.0 / fit["rB"][ku], size=(S, len(ku[0])))
    BB = np.zeros((S, K, K))
    BB[:, ku[0], ku[1]] = Bu
    BB[:, ku[1], ku[0]] = Bu
    return TH, BB


def run_one(args):
    v, R, rep, f, ndr = args
    t0 = time.time()
    A, z = village(v)
    n = len(A)
    p = R / (kappa(A) - 1)
    seen, O = person_friend_sample(A, f, np.random.default_rng([v, rep, 2026]))
    hp = hyper(A, seen, O)
    TH, BB = gibbs_collapsed(A, O, z, hp, 1500, 500, 2, np.random.default_rng([v, rep, 7]))   # 500 samples
    TH100, BB100 = TH[::NPOST // M], BB[::NPOST // M]
    fv = cavi_fixed(A, O, z, hp, False, trace=True)
    fc = cavi_fixed(A, O, z, hp, True, trace=True)
    cav = {}
    for name, fit in (("vi", fv), ("vic", fc)):
        e = np.diff(fit["elbo"])
        cav[name] = dict(iters=fit["iters"], converged=fit["converged"], elbo_final=fit["elbo"][-1],
                         elbo_min_step=float(e.min()) if len(e) else 0.0,
                         elbo_monotone=bool(np.all(e >= -1e-8 * abs(fit["elbo"][-1]))), elbo=fit["elbo"][:60])
    W = {"r0": worlds(A, O, z, TH100, BB100, 0, M, None),
         "r2": worlds(A, O, z, TH100, BB100, 2, M, np.random.default_rng([v, rep, 12])),
         "r3": worlds(A, O, z, TH100, BB100, 3, M, np.random.default_rng([v, rep, 13])),
         "vi": vi_worlds(A, O, z, fv, "indep", M, np.random.default_rng([v, rep, 20])),
         "vic": vi_worlds(A, O, z, fc, "hier", M, np.random.default_rng([v, rep, 21])),
         "oracle": A[None].astype(float)}
    W["r0p"], pi = r0p_world(A, O, seen, p)
    THq, BBq = q_samples(fc, z, NPOST, np.random.default_rng([v, rep, 22]))
    res = dict(v=v, R=R, rep=rep, f=f, n=n, p=p, hp=hp, pi_r0p=pi, n_seen=int(seen.sum()), cavi=cav,
               calib=dict(r3=calib(A, O, z, TH, BB), vic=calib(A, O, z, THq, BBq)), reps=[])
    thr = 0.25 * n
    cands = list(np.argsort(-np.where(O, A, 0).sum(1))[:NCAND])
    bad = lambda LE, S, st: float(np.mean(cascade_sizes(LE, S, n, st) > thr))
    for rr in range(ndr):
        Up, Sp = make_draws(n, R_PLAN, np.random.default_rng([v, rep, int(10 * R), 1, rr, int(100 * f)]))
        Ue, Se = make_draws(n, R_EVAL, np.random.default_rng([v, rep, int(10 * R), 2, rr, int(100 * f)]))
        LEt = live_edges(A[None].astype(float), Ue, p)
        d = dict(truth_none=bad(LEt, Se, []), arm={})
        for m in ARMS:
            LEp, LEe = live_edges(W[m], Up, p), live_edges(W[m], Ue, p)
            sets = greedy(LEp, Sp, n, cands, KMAX, thr, "bad")
            own = [bad(LEe, Se, s) for s in sets]
            tru = [bad(LEt, Se, s) for s in sets]
            ok = [i for i, x in enumerate(own) if x <= DELTA]
            ki = ok[0] if ok else KMAX - 1
            d["arm"][m] = dict(own_none=bad(LEe, Se, []), k=ki + 1, feasible=bool(ok), own_bad=own[ki], truth_bad=tru[ki],
                               fixed={str(k): tru[k - 1] for k in FIXED_K}, own=own, truth=tru, order=[int(x) for x in sets[-1]],
                               meandeg=float(W[m].sum((1, 2)).mean() / n))
        res["reps"].append(d)
    res["t"] = time.time() - t0
    d = res["reps"][0]["arm"]
    print(f"v{v} R{R} rep{rep} f{f} ndr{ndr} | " + " ".join(f"{m}:k{x['k']} t{x['truth_bad']:.2f}" for m, x in d.items())
          + f" | {res['t']:.0f}s", flush=True)
    return res


def jobs_for(stage):
    if stage == "main":       # parts A-D: all villages n>=60 at f=0.2, 3 draw replications each
        return [(v, R, rep, 0.2, 3) for v in all_villages() for R in RS for rep in range(REPS)]
    if stage == "fsweep":     # part E: original 10, f in {0.1, 0.45} (f=0.2 comes from main)
        return [(v, R, rep, f, 3) for f in (0.1, 0.45) for v in ORIG10 for R in RS for rep in range(REPS)]
    if stage == "smoke":
        return [(16, 1.0, 0, 0.2, 1)]
    raise ValueError(stage)


if __name__ == "__main__":
    stage = sys.argv[1]
    jobs = jobs_for(stage)
    jobs.sort(key=lambda j: -village(j[0])[0].shape[0] * j[4])   # big jobs first
    os.makedirs(os.path.join(OUT, stage), exist_ok=True)
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 9) as pool:
        rows = []
        for r in pool.imap_unordered(run_one, jobs):
            rows.append(r)
            with open(os.path.join(OUT, stage, "partial.jsonl"), "a") as fh:
                fh.write(json.dumps(r) + "\n")
    json.dump(rows, open(os.path.join(OUT, stage, "results.json"), "w"))
