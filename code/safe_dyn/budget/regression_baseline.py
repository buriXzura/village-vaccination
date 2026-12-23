"""Linear-regression degree baseline vs Ek-rank (quick check, 2026-12-16).

python regression_baseline.py [workers]  -> results/regression_baseline/{jobs.jsonl,summary.json}

For each random survey (survey-share's nested surveys, shares 10% and 20%, reps 0 and 1), fit OLS of degree on household
attributes using the interviewed households of all 68 villages (their degree is known exactly), then rank households by
predicted degree and vaccinate the top K (budgets 5/10/15%). Interviewed households keep their true degree. Variants:
  reg-attrs   : pooled OLS on [1, Z]
  reg-village : + village intercept, empirical-Bayes shrunk mean residual
  reg-seen    : reg-village, and an unseen household's score = its seen ties + yhat * (unseen others)/(n - 1)
Scored at R = 1.0 with the ablation's scoring draws; Ek-rank is recomputed from ablation's stored order as a gate.
Regret uses survey-share's oracle and L(empty), as in ablation."""
import os, sys, json
from multiprocessing import get_context
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "cascade"))
from run_budget import draws, NSCORE, BUDGETS  # noqa: E402
from survey_share import SSurvey, OUT as SS_OUT  # noqa: E402
from common import live_edges, cascade_sizes  # noqa: E402
from vmodel import village, kappa  # noqa: E402
from run3 import all_villages  # noqa: E402

OUT = os.path.join(HERE, "results", "regression_baseline")
AB = os.path.join(HERE, "results", "ablation", "jobs.jsonl")
SHARES_RUN = ["10", "20"]
REPS = [0, 1]


def predictions(rep, st):
    """Return {v: {variant: score vector}} for one rep and survey share."""
    vs = all_villages()
    S = {v: SSurvey(v, rep, float(st) / 100) for v in vs}
    X, y, vid = [], [], []
    for v in vs:
        s = S[v]
        d = s.A.sum(1)
        for i in np.flatnonzero(s.seen):
            X.append(np.r_[1.0, s.Z[i]]); y.append(d[i]); vid.append(v)
    X, y, vid = np.array(X), np.array(y, float), np.array(vid)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ beta
    # empirical-Bayes village intercepts: u_v = n_v / (n_v + s2e / s2u) * mean residual
    groups = {v: res[vid == v] for v in vs}
    s2e = np.mean([np.var(g, ddof=1) for g in groups.values() if len(g) > 1])
    means = np.array([g.mean() for g in groups.values()])
    nbar = np.mean([len(g) for g in groups.values()])
    s2u = max(np.var(means, ddof=1) - s2e / nbar, 1e-6)
    u = {v: len(g) / (len(g) + s2e / s2u) * g.mean() for v, g in groups.items()}
    out = {}
    for v in vs:
        s = S[v]
        n, d = s.n, s.A.sum(1)
        Xa = np.column_stack([np.ones(n), s.Z])
        y1 = Xa @ beta
        y2 = y1 + u[v]
        seen_ties = s.AS.sum(1)
        n_unseen_others = (n - s.seen.sum() - 1)
        y3 = seen_ties + np.maximum(y2, 0) * n_unseen_others / (n - 1)
        o = {}
        for name, yh in (("reg-attrs", y1), ("reg-village", y2), ("reg-seen", y3)):
            sc = np.where(s.seen, d, yh)
            o[name] = sc
        out[v] = o
    return out, dict(beta=beta.tolist(), s2e=float(s2e), s2u=float(s2u), n_train=int(len(y)))


def job(args):
    v, rep, preds, ek_orders = args
    A, _ = village(v)
    n = len(A)
    pR = 1.0 / (kappa(A) - 1)
    ns = max(2, int(round(0.03 * n)))
    Ks = [int(np.ceil(b * n)) for b in BUDGETS]
    Us, Ss = draws(n, NSCORE, ns, np.random.default_rng([v, rep, 10, 2]))
    LEt = live_edges(A[None].astype(float), Us, pR)
    sc = lambda S: float(cascade_sizes(LEt, Ss, n, S).mean())
    r = dict(v=v, rep=rep, n=n, Ks=Ks, arms={})
    for st, P in preds.items():
        for name, score in P.items():
            order = [int(i) for i in np.argsort(-score, kind="stable")[:max(Ks)]]
            r["arms"][f"{st}|{name}"] = {str(K): sc(order[:K]) for K in Ks}
        eo = ek_orders[st]
        r["arms"][f"{st}|Ek-rank-recomputed"] = {str(K): sc(eo[:K]) for K in Ks}
    print(f"v{v} rep{rep}", flush=True)
    return r


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    os.makedirs(OUT, exist_ok=True)
    ab = {(r["v"], r["rep"]): r for r in map(json.loads, open(AB))}
    ss = {(r["v"], r["rep"]): r for r in map(json.loads, open(os.path.join(SS_OUT, "jobs.jsonl")))}
    fits = {}
    args = []
    for rep in REPS:
        P = {}
        for st in SHARES_RUN:
            P[st], fits[f"{rep}|{st}"] = predictions(rep, st)
        for v in all_villages():
            args.append((v, rep, {st: P[st][v] for st in SHARES_RUN},
                         {st: ab[(v, rep)]["A"][st]["Ek-rank"]["order"] for st in SHARES_RUN}))
    with get_context("spawn").Pool(workers) as pool:
        rows = pool.map(job, args)
    with open(os.path.join(OUT, "jobs.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    # regret, gate
    reg = {}
    gate_ok, gate_n = 0, 0
    for r in rows:
        old = ss[(r["v"], r["rep"])]
        ab_r = ab[(r["v"], r["rep"])]
        for bi, K in enumerate(r["Ks"]):
            lo = old["arms"]["oracle"]["scores"][str(K)]["mean"]
            hi = old["empty"]["mean"]
            for key, s in r["arms"].items():
                st, name = key.split("|")
                reg.setdefault(f"b{int(BUDGETS[bi] * 100)}|{st}|{name}", []).append((s[str(K)] - lo) / (hi - lo))
            for st in SHARES_RUN:
                gate_n += 1
                gate_ok += r["arms"][f"{st}|Ek-rank-recomputed"][str(K)] == ab_r["A"][st]["Ek-rank"]["scores"][str(K)]["mean"]
    summ = {k: dict(mean=float(np.mean(x)), se=float(np.std(x, ddof=1) / np.sqrt(len(x))), n=len(x)) for k, x in reg.items()}
    out = dict(regret=summ, gate_ek_equal=f"{gate_ok}/{gate_n}", fits=fits)
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print("gate Ek-rank recomputed == ablation:", out["gate_ek_equal"])
    for k in sorted(summ):
        print(f"{k:32s} {summ[k]['mean']:.3f} ({summ[k]['se']:.3f})")


if __name__ == "__main__":
    main()
