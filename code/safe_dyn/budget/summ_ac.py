"""Summarise EXPLORATORY adaptive-controls jobs against results/adaptive_controls/prereg.json block "AC".  python summ_ac.py
Random and adaptive hub-first are reused from results/adaptive/jobs.jsonl (same oracle, L(empty), planning and scoring draws)."""
import os, json
import numpy as np
from summ_budget import vboot
import m3  # noqa: F401  (sets the villages path)
from vmodel import village

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "adaptive_controls")
AD = os.path.join(HERE, "results", "adaptive")
RULES = ["random", "hub-first", "hub-one-shot", "most-named", "true-degree"]
CPS = ["10", "20"]
ARMS = ["MAP-pooled", "observed", "blind"]
BUD = (5, 10, 15)


def mci(rows, f):
    vals = [y for y in map(f, rows) if y is not None]
    return dict(mean=float(np.mean(vals)), se=vboot(rows, f), n=len(vals))


def reg(x, rule, cp, arm, bi=1):
    K = str(x["Ks"][bi])
    lo = x["oracle"]["scores"][K]["mean"]
    den = x["empty"]["mean"] - lo
    return None if den <= 0 else (x["cp"][cp][rule][arm]["scores"][K]["mean"] - lo) / den


def main():
    AJ = {(r["v"], r["rep"]): r for r in map(json.loads, open(os.path.join(AD, "jobs.jsonl")))}
    rows = [json.loads(l) for l in open(os.path.join(OUT, "jobs.jsonl"))]
    for x in rows:
        old = AJ[(x["v"], x["rep"])]
        assert x["empty"] == old["empty"] and x["oracle"] == old["oracle"]
        for cp in CPS:
            for r in ("random", "hub-first"):
                x["cp"][cp][r] = old["cp"][cp][r]
    S = dict(n_jobs=len(rows), gate_fail=sum(not all(x["gate"].values()) for x in rows))
    T = {f"b{b}|{cp}|{r}|{a}": mci(rows, lambda x, r=r, cp=cp, a=a, bi=bi: reg(x, r, cp, a, bi))
         for bi, b in enumerate(BUD) for cp in CPS for r in RULES for a in ARMS}
    S["regret"] = T
    m = lambda cp, r, a="MAP-pooled": T[f"b10|{cp}|{r}|{a}"]["mean"]
    dd = lambda f: mci(rows, f)
    D = {}
    for cp in CPS:
        for r in ("hub-one-shot", "most-named", "true-degree", "random"):
            D[f"{cp}|{r}-hub-first"] = dd(lambda x, r=r, cp=cp: reg(x, r, cp, "MAP-pooled") - reg(x, "hub-first", cp, "MAP-pooled"))
        D[f"{cp}|most-named-random"] = dd(lambda x, cp=cp: reg(x, "most-named", cp, "MAP-pooled") - reg(x, "random", cp, "MAP-pooled"))
        for r in RULES:
            D[f"{cp}|{r}|obs-MAP"] = dd(lambda x, r=r, cp=cp: reg(x, r, cp, "observed") - reg(x, r, cp, "MAP-pooled"))
    gap = lambda x, r: reg(x, r, "20", "observed") - reg(x, r, "20", "MAP-pooled")
    D["20|gap most-named - gap random"] = dd(lambda x: gap(x, "most-named") - gap(x, "random"))
    S["diff10"] = D
    V = {}
    V["C1"] = dict(diff=D["20|hub-one-shot-hub-first"]); V["C1"]["holds"] = abs(V["C1"]["diff"]["mean"]) <= 0.010
    V["C2"] = dict(hub=m("20", "hub-first"), most_named=m("20", "most-named"), random=m("20", "random"))
    V["C2"]["holds"] = bool(V["C2"]["hub"] < V["C2"]["most_named"] < V["C2"]["random"])
    V["C3"] = {cp: D[f"{cp}|true-degree-hub-first"] for cp in CPS}
    V["C3"]["holds"] = all(V["C3"][cp]["mean"] <= 0 for cp in CPS)
    V["C4"] = dict(most_named=D["20|most-named|obs-MAP"], random=D["20|random|obs-MAP"], diff=D["20|gap most-named - gap random"])
    V["C4"]["holds"] = V["C4"]["most_named"]["mean"] < V["C4"]["random"]["mean"]
    S["predictions"] = V
    S["verdicts"] = {k: "SUPPORTED" if v["holds"] else "NOT SUPPORTED" for k, v in V.items()}
    # descriptives: coverage of the oracle's 10% picks by the interviewees; interviewee true degree / village mean
    Dg = {v: village(v)[0].sum(1) for v in {x["v"] for x in rows}}
    desc = {}
    for cp in CPS:
        for r in RULES:
            def cov(x, r=r, cp=cp):
                K = x["Ks"][1]
                return len(set(x["oracle"]["order"][:K]) & set(x["cp"][cp][r]["seen"])) / K

            def dg(x, r=r, cp=cp):
                return float(Dg[x["v"]][x["cp"][cp][r]["seen"]].mean() / Dg[x["v"]].mean())
            desc[f"{cp}|{r}"] = dict(coverage=mci(rows, cov), seen_deg=mci(rows, dg))
    S["descriptive"] = desc
    S["seconds"] = dict(total=sum(x["t"] for x in rows), max=max(x["t"] for x in rows))
    json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(json.dumps(dict(n_jobs=len(rows), gate_fail=S["gate_fail"], verdicts=S["verdicts"]), indent=1))
    for b in BUD:
        print(f"\n== budget {b}%: regret (SE), MAP-pooled / observed / blind")
        for cp in CPS:
            for r in RULES:
                print(f"  {cp}% {r:13s}", "".join(f"{T[f'b{b}|{cp}|{r}|{a}']['mean']:.3f} ({T[f'b{b}|{cp}|{r}|{a}']['se']:.3f})".rjust(16) for a in ARMS))
    print("\n== differences, 10% budget")
    for k, x in D.items():
        print(f"  {k:34s} {x['mean']:+.3f} ({x['se']:.3f})")
    print("\n== predictions", json.dumps(V, indent=1))
    print("\n== descriptive: coverage of oracle 10% picks, interviewee degree / village mean")
    for k, x in desc.items():
        print(f"  {k:18s} coverage {x['coverage']['mean']:.3f}  seen deg {x['seen_deg']['mean']:.3f}")


if __name__ == "__main__":
    main()
