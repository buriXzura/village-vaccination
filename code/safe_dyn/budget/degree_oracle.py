"""Is degree enough on the TRUE networks? Rank by true degree vs the stored greedy oracle, fixed doses, R = 1,
same scoring draws as survey-share. Exploratory, no prereg. Run: python degree_oracle.py"""
import os, json, sys
from multiprocessing import get_context
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
from run_budget import draws, NSCORE, BUDGETS
from common import live_edges, cascade_sizes
from vmodel import village, kappa
HERE = os.path.dirname(os.path.abspath(__file__))


def old():
    p = os.path.join(HERE, "results/survey_share/jobs.jsonl")
    return {(r["v"], r["rep"]): r for r in map(json.loads, open(p))}


def job(a):
    v, rep, o = a
    A, _ = village(v); n = len(A)
    ns = max(2, int(round(0.03 * n)))
    Us, Ss = draws(n, NSCORE, ns, np.random.default_rng([v, rep, 10, 2]))
    LE = live_edges(A[None].astype(float), Us, 1.0 / (kappa(A) - 1))
    sc = lambda S: float(cascade_sizes(LE, Ss, n, S).mean())
    order = [int(i) for i in np.argsort(-A.sum(1), kind="stable")]
    L0 = sc([]); out = dict(v=v, rep=rep, gate=L0 == o["empty"]["mean"], reg={}, ov={})
    for b in BUDGETS:
        K = int(np.ceil(b * n)); lo = o["arms"]["oracle"]["scores"][str(K)]["mean"]
        out["reg"][str(b)] = (sc(order[:K]) - lo) / (L0 - lo)
        out["ov"][str(b)] = len(set(order[:K]) & set(o["arms"]["oracle"]["order"][:K])) / K
    return out


if __name__ == "__main__":
    O = old()
    with get_context("spawn").Pool(6) as p:
        R = p.map(job, [(v, r, o) for (v, r), o in sorted(O.items())])
    vs = sorted({r["v"] for r in R}); S = {"n": len(R), "gate_fail": sum(not r["gate"] for r in R)}
    for b in map(str, BUDGETS):
        x = np.array([np.mean([r["reg"][b] for r in R if r["v"] == v]) for v in vs])
        S[b] = dict(regret=float(x.mean()), se=float(x.std(ddof=1) / np.sqrt(len(x))), overlap=float(np.mean([r["ov"][b] for r in R])))
    os.makedirs(os.path.join(HERE, "results/degree_oracle"), exist_ok=True)
    json.dump(dict(summary=S, rows=R), open(os.path.join(HERE, "results/degree_oracle/summary.json"), "w"))
    print(json.dumps(S, indent=1))
