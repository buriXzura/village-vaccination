"""Hub-first interviewing driven by EM or by linear regression instead of the full model. Same 5% start, rounds and sizes as m4_adaptive.
Interview rule | planner, scored at 10% and 20% surveys, doses 5/10/15%:
  em|em, reg|reg           each method picks interviews and plans
  m4hub|em                 interviews chosen by the full model, plan by EM
  random|em, random|reg    random interviews of the same size
Gate: rescoring m4_adaptive's stored hub-first order reproduces its stored score. python em_adaptive.py <workers>"""
import os, sys, json, time
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[_k] = "1"
from multiprocessing import get_context
import numpy as np
import nonbayes_baselines as NB
from adaptive import TARGETS, size, OUT as AD_OUT
OUT = os.path.join(NB.HERE, "results", "em_adaptive"); VS = NB.VS; CP = {2: "10", 6: "20"}


def reg(S):
    """regression_baseline's reg-seen, for any survey object."""
    X, y, vi = [], [], []
    for v in VS:
        s = S[v]; i = np.flatnonzero(s.seen); X.append(np.column_stack([np.ones(len(i)), s.Z[i]])); y.append(s.A.sum(1)[i]); vi += [v] * len(i)
    X, y, vi = np.vstack(X), np.concatenate(y).astype(float), np.array(vi); b = np.linalg.lstsq(X, y, rcond=None)[0]; g = {v: (y - X @ b)[vi == v] for v in VS}
    s2e = np.mean([np.var(q, ddof=1) for q in g.values() if len(q) > 1]); s2u = max(np.var([q.mean() for q in g.values()], ddof=1) - s2e / np.mean([len(q) for q in g.values()]), 1e-6); out = {}
    for v in VS:
        s = S[v]; q = g[v]; yh = np.column_stack([np.ones(s.n), s.Z]) @ b + len(q) / (len(q) + s2e / s2u) * q.mean()
        out[v] = np.where(s.seen, s.A.sum(1), s.AS.sum(1) + np.maximum(yh, 0) * (s.n - s.seen.sum() - 1) / (s.n - 1))
    return out


score = {"em": lambda S: NB.em(S)[0], "reg": reg}


def chains(rep):
    P = {}; info = {}
    mk = lambda seen: {v: NB.SSurvey(v, rep, None, seen=seen[v]) for v in VS}
    for m in score:
        seen = {v: [int(i) for i in np.flatnonzero(NB.SSurvey(v, rep, 0.05).seen)] for v in VS}
        for k in range(1, len(TARGETS)):
            x = score[m](mk(seen))
            for v in VS:
                b = size(TARGETS[k], len(x[v])) - len(seen[v]); u = set(seen[v]); seen[v] = seen[v] + [int(i) for i in np.argsort(-x[v], kind="stable") if i not in u][:b]
            if k in CP:
                S = mk(seen); P[f"{CP[k]}|{m}|{m}"] = score[m](S)
                if m == "em": info[f"{CP[k]}|em"] = NB.em(S)[1]
    J = {r["v"]: r for r in map(json.loads, open(os.path.join(NB.HERE, "results/m4_adaptive/jobs.jsonl"))) if r["rep"] == rep}
    for c in CP.values():
        S = mk({v: J[v]["cp"][c]["hub-first"]["seen"] for v in VS}); P[f"{c}|m4hub|em"], info[f"{c}|m4hub"] = NB.em(S)
        S = mk({v: J[v]["cp"][c]["random"]["seen"] for v in VS})
        for m in score: P[f"{c}|random|{m}"] = score[m](S)
    G = {v: J[v]["cp"]["20"]["hub-first"]["order"] for v in VS}
    for v in VS: # gate arm as a score vector that reproduces the stored order
        pass
    gate = {v: np.array([len(G[v]) - G[v].index(i) if i in G[v] else 0 for i in range(len(P["10|em|em"][v]))], float) for v in VS}; P["20|gate|m4"] = gate
    return rep, P, info


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); t = time.time()
    if not os.path.exists(os.path.join(OUT, "prereg.json")):
        json.dump({"filed": "2026-12-23, before any run", "EA1": "20% survey, doses 5%: EM hub-first beats EM random by > 2 SE", "EA2": "20%, doses 10%: EM hub-first beats EM random (mean > 0)",
                   "EA3": "20%, doses 10%: EM hub-first has lower regret than the full model's hub-first (mean < 0)"}, open(os.path.join(OUT, "prereg.json"), "w"), indent=1)
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        F = {r: (P, i) for r, P, i in pool.map(chains, (0, 1))}; print(f"chains {time.time()-t:.0f}s", {k: v[1] for k, v in F.items()}, flush=True); rows = []
        for r in pool.imap_unordered(NB.job, [(v, r, {k: x[v] for k, x in F[r][0].items()}) for r in (0, 1) for v in VS]):
            rows.append(r); print(len(rows), end=" ", flush=True)
    json.dump(rows, open(os.path.join(OUT, "jobs.json"), "w"))
    ref = {(r["v"], r["rep"]): r for r in map(json.loads, open(os.path.join(NB.HERE, "results/m4_adaptive/jobs.jsonl")))}; ad = {(r["v"], r["rep"]): r for r in map(json.loads, open(os.path.join(AD_OUT, "jobs.jsonl")))}; L = {}; bad = 0
    for r in rows:
        key = (r["v"], r["rep"]); q = ad[key]; m = ref[key]["cp"]
        for bi, K in enumerate(map(str, r["Ks"])):
            lo = q["oracle"]["scores"][K]["mean"]; g = lambda x: (x - lo) / (q["empty"]["mean"] - lo); bad += abs(r["arms"]["20|gate|m4"][K] - m["20"]["hub-first"]["scores"][K]) > 1e-9
            A = {k: x[K] for k, x in r["arms"].items() if "gate" not in k}
            for c in CP.values():
                A[f"{c}|m4hub|m4"] = m[c]["hub-first"]["scores"][K]; A[f"{c}|random|m4"] = m[c]["random"]["scores"][K]; A[f"{c}|m3hub|m3"] = q["cp"][c]["hub-first"]["MAP-pooled"]["scores"][K]["mean"]
            for k, x in A.items(): L.setdefault((f"b{(5, 10, 15)[bi]}|{k}"), {})[key] = g(x)
    B = np.random.default_rng(0).integers(0, len(VS), (2000, len(VS))); O = [(v, r) for v in VS for r in (0, 1)]
    def ms(f): x = np.array([f(o) for o in O]).reshape(-1, 2).mean(1); return round(float(x.mean()), 4), round(float(x[B].mean(1).std()), 4)
    D = {k: ms(lambda o: L[k][o]) for k in sorted(L)}; df = {}
    for b in ("b5", "b10", "b15"):
        for c in CP.values():
            for a, z in (("random|em", "em|em"), ("random|reg", "reg|reg"), ("m4hub|m4", "em|em"), ("m4hub|m4", "m4hub|em"), ("m3hub|m3", "em|em"), ("em|em", "reg|reg")): df[f"{b}|{c}: {a} - {z}"] = ms(lambda o: L[f"{b}|{c}|{a}"][o] - L[f"{b}|{c}|{z}"][o])
    json.dump(dict(gate_bad=bad, regret=D, diff=df, em={r: F[r][1] for r in F}), open(os.path.join(OUT, "summary.json"), "w"), indent=1); print("\ngate mismatches", bad)
    for k, x in list(D.items()) + list(df.items()): print(k, x)
    print(f"done {time.time()-t:.0f}s")
