"""Rebuild the report's main tables from the saved results. Needs only NumPy; no data download, a few seconds.
Run: python reproduce_tables.py"""
import json
import os
import sys

import numpy as np

B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "code", "safe_dyn", "budget")
sys.path.insert(0, B)
import fixed_k_safety as fk  # noqa: E402

load = lambda n, f="summary.json": json.load(open(os.path.join(B, "results", n, f)))
ss, nb, ma, ad, abl = (load(n) for n in ("survey_share", "nonbayes", "m4_adaptive", "adaptive", "ablation"))
c = lambda r: f"{r['mean']:.3f} ({r['se']:.3f})"

print("Table 1. Regret, doses for 10% of households (survey 5 / 10 / 20%)")
for name, src, key in (("Full model", nb, "b10|{}|M4-greedy"), ("Household sociability model (EM)", nb, "b10|{}|em"),
                       ("Linear regression", nb, "b10|{}|reg-seen"), ("Observed ties only", ss, "b10|s{}|observed"),
                       ("Acquaintance immunisation", ss, "b10|s{}|acq-ask"), ("Random households", ss, "b10|s{}|random")):
    print(f"  {name:34s}", "  ".join(c(src["regret"][key.format(s)]) for s in (5, 10, 20)))

print("\nAppendix baselines, same doses")
for name, key in (("Full model, ranking", "M4-rank"), ("Logistic link prediction", "logit"), ("Boosted trees", "gbm"),
                  ("Matrix completion, rank 2", "svd-2"), ("Seen ties scaled by survey share", "scaled")):
    print(f"  {name:34s}", "  ".join(c(nb["regret"][f"b10|{s}|{key}"]) for s in (5, 10, 20)))

print("\nFigure 4. Parts of the model, 10% survey")
for name, key in (("Observed ties only", "observed"), ("Density only", "density-only"), ("+ household features", "no-caste"),
                  ("+ caste mixing = simpler model", "full")):
    print(f"  {name:34s}", c(abl["A"][f"b10|10|{key}"]))
print(f"  {'+ sociability = full model':34s}", c(nb["regret"]["b10|10|M4-greedy"]))

# Table 2: unsafe = true P(outbreak > 25%) above 0.12; standard errors clustered by village.
P = fk.load()
for r in map(json.loads, open(os.path.join(B, "results", "em_safety", "jobs.jsonl"))):
    if r["arm"] == "EM-draw":
        for R, x in r["safety"].items():
            P[("EM-draw", r["v"], r["rep"], R)] = dict(truth=x["truth"], k=x["k"])
keys = sorted(k[1:] for k in P if k[0] == "M4-NUTS")
bad = lambda a, key, k: float(P[(a,) + key]["truth"][k - 1] > fk.UNSAFE)
k_of = lambda a, key: P[(a,) + key]["k"]


def clustered(x):
    v = np.array([k[0] for k in keys]); m = np.array([np.mean(np.array(x)[v == u]) for u in np.unique(v)])
    return f"{m.mean():+.3f} ({m.std(ddof=1) / np.sqrt(len(m)):.3f})"


print(f"\nTable 2. Safety target, 20% survey, {len(keys)} cases: unsafe, mean doses, gap from which / how many")
for name, a in (("Observed ties only", "observed"), ("Household sociability model (EM)", "EM-draw"),
                ("Simpler model, posterior", "M3-NUTS"), ("Full model, posterior means", "M4-plug"),
                ("Full model, posterior", "M4-NUTS"), ("Knows the network", "oracle")):
    own = np.mean([bad(a, q, k_of(a, q)) for q in keys]); d = np.mean([k_of(a, q) for q in keys])
    ref = [bad("M4-NUTS", q, k_of("M4-NUTS", q)) for q in keys]
    which = [bad(a, q, k_of("M4-NUTS", q)) - r for q, r in zip(keys, ref)]
    many = [bad("M4-NUTS", q, k_of(a, q)) - r for q, r in zip(keys, ref)]
    print(f"  {name:34s} {own:.3f}  {d:4.1f}  {clustered(which)}  {clustered(many)}")

print("\nSection 5.3. Regret at 10 / 15 / 20% surveys")
for b in (5, 10):
    for rule in ("random", "hub-first"):
        print(f"  doses {b:2d}%, simpler model, {rule:9s}", "  ".join(c(ad["regret"][f"b{b}|{s}|{rule}|MAP-pooled"]) for s in (10, 15, 20)))
        print(f"  doses {b:2d}%, full model,    {rule:9s}", "  ".join(c(ma["regret"][f"b{b}|{s}|{rule}|M4"]) for s in (10, 15, 20)))

d = load("degree_oracle")["summary"]
print("\nVaccinating by true number of ties:", "  ".join(f"{d[b]['regret']:.3f} ({d[b]['se']:.3f})" for b in ("0.05", "0.1", "0.15")))
