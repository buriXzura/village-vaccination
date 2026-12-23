"""Summarise adaptive jobs against results/adaptive/prereg.json block "AD".  python summ_ad.py"""
import os, json
import numpy as np
from summ_budget import vboot
import m3  # noqa: F401  (sets the villages path)
from vmodel import village

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "adaptive")
RULES = ["random", "hub-first", "plan-check", "snowball"]
ADAPT = ["hub-first", "plan-check", "snowball"]
CPS = ["10", "15", "20"]
ARMS = ["MAP-pooled", "observed", "blind"]


def reg(x, rule, cp, arm, bi=1):
    K = str(x["Ks"][bi])
    lo = x["oracle"]["scores"][K]["mean"]
    den = x["empty"]["mean"] - lo
    return None if den <= 0 else (x["cp"][cp][rule][arm]["scores"][K]["mean"] - lo) / den


def mci(rows, f):
    vals = [y for y in map(f, rows) if y is not None]
    return dict(mean=float(np.mean(vals)), se=vboot(rows, f), n=len(vals))


def main():
    rows = [json.loads(l) for l in open(os.path.join(OUT, "jobs.jsonl"))]
    S = dict(n_jobs=len(rows))
    T = {f"b{b}|{cp}|{r}|{a}": mci(rows, lambda x, r=r, cp=cp, a=a, bi=bi: reg(x, r, cp, a, bi))
         for bi, b in enumerate((5, 10, 15)) for cp in CPS for r in RULES for a in ARMS}
    S["regret"] = T
    m = lambda cp, r, a="MAP-pooled": T[f"b10|{cp}|{r}|{a}"]["mean"]
    dd = lambda r1, cp1, r2, cp2, a="MAP-pooled": mci(rows, lambda x: reg(x, r1, cp1, a) - reg(x, r2, cp2, a))
    D = {}
    for cp in CPS:
        for r in ADAPT:
            D[f"{cp}|{r}-random"] = dd(r, cp, "random", cp)
            D[f"{cp}|{r}-random|observed"] = dd(r, cp, "random", cp, "observed")
        D[f"{cp}|plan-check-hub-first"] = dd("plan-check", cp, "hub-first", cp)
        D[f"{cp}|snowball-hub-first"] = dd("snowball", cp, "hub-first", cp)
        for r in RULES:
            D[f"{cp}|{r}|observed-MAP"] = mci(rows, lambda x, r=r, cp=cp: reg(x, r, cp, "observed") - reg(x, r, cp, "MAP-pooled"))
    for cp in CPS:
        for r in ADAPT:
            D[f"{r}@{cp}-random@20"] = dd(r, cp, "random", "20")
    S["diff10"] = D
    best = {cp: min(ADAPT, key=lambda r: m(cp, r)) for cp in CPS}
    V = {}
    V["A1"] = dict(hub=m("10", "hub-first"), plan=m("10", "plan-check"), random=m("10", "random"))
    V["A1"]["holds"] = bool(V["A1"]["hub"] < V["A1"]["random"] and V["A1"]["plan"] < V["A1"]["random"])
    V["A2"] = dict(best10=best["10"], adv10=m("10", "random") - m("10", best["10"]), best20=best["20"], adv20=m("20", "random") - m("20", best["20"]))
    V["A2"]["holds"] = bool(V["A2"]["adv10"] > V["A2"]["adv20"])
    V["A3"] = dict(plan=m("10", "plan-check"), hub=m("10", "hub-first"))
    V["A3"]["holds"] = bool(V["A3"]["plan"] <= V["A3"]["hub"])
    V["A4"] = dict(best15=best["15"], r_best15=m("15", best["15"]), random20=m("20", "random"),
                   diff=D[f"{best['15']}@15-random@20"], best10=best["10"], r_best10=m("10", best["10"]), diff10=D[f"{best['10']}@10-random@20"])
    V["A4"]["holds"] = bool(V["A4"]["r_best15"] <= V["A4"]["random20"])
    V["A5"] = dict(snow=m("10", "snowball"), random=m("10", "random"), hub=m("10", "hub-first"))
    V["A5"]["holds"] = bool(V["A5"]["snow"] < V["A5"]["random"] and V["A5"]["snow"] > V["A5"]["hub"])
    V["A6"] = dict(gap_hub=D["10|hub-first|observed-MAP"]["mean"], gap_random=D["10|random|observed-MAP"]["mean"])
    V["A6"]["holds"] = bool(V["A6"]["gap_hub"] < V["A6"]["gap_random"])
    S["predictions"] = V
    S["verdicts"] = {k: "SUPPORTED" if V[k]["holds"] else "NOT SUPPORTED" for k in V}
    # descriptive: interviewee degree, oracle picks interviewed, overlap
    deg, cover, ov = {}, {}, {}
    Dg = {v: village(v)[0].sum(1) for v in {x["v"] for x in rows}}
    for cp in CPS:
        for r in RULES:
            deg[f"{cp}|{r}"] = mci(rows, lambda x, cp=cp, r=r: float(Dg[x["v"]][x["cp"][cp][r]["seen"]].mean() / Dg[x["v"]].mean()))
            cover[f"{cp}|{r}"] = mci(rows, lambda x, cp=cp, r=r: float(np.mean([i in set(x["cp"][cp][r]["seen"]) for i in x["oracle"]["order"][:x["Ks"][1]]])))
        ov[cp] = mci(rows, lambda x, cp=cp: (lambda a, b: len(a & b) / len(a | b))(set(x["cp"][cp]["hub-first"]["seen"]), set(x["cp"][cp]["plan-check"]["seen"])))
    S["interviewee_degree_ratio"], S["oracle10_interviewed"], S["jaccard_hub_plan"] = deg, cover, ov
    fits = {}
    for rep in sorted({x["rep"] for x in rows}):
        F = json.load(open(os.path.join(OUT, f"fits_rep{rep}.json")))["fits"]
        fits[rep] = {r: dict(mu=[F["r0"]["mu"]] + [F[f"{r}|r{k}"]["mu"] for k in range(1, 7)],
                             alpha_sd=[F["r0"]["alpha_sd"]] + [F[f"{r}|r{k}"]["alpha_sd"] for k in range(1, 7)]) for r in RULES}
    S["fits_by_round"] = fits
    json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(json.dumps(dict(n_jobs=len(rows), verdicts=S["verdicts"]), indent=1))
    for bi, b in enumerate((5, 10, 15)):
        print(f"\n== budget {b}%: regret (SE)")
        for a in ARMS:
            print(" ", a)
            for r in RULES:
                print("   ", r.ljust(11), "".join(f"{T[k]['mean']:.3f} ({T[k]['se']:.3f})".rjust(16) for k in [f"b{b}|{cp}|{r}|{a}" for cp in CPS]))
    print("\n== differences at 10% budget")
    for k, x in D.items():
        print(f"  {k:36s} {x['mean']:+.3f} ({x['se']:.3f})")
    print("\n== predictions", json.dumps(V, indent=1))
    print("\n== interviewee degree / village mean", {k: round(x["mean"], 3) for k, x in deg.items()})
    print("== oracle 10% picks interviewed", {k: round(x["mean"], 3) for k, x in cover.items()})
    print("== Jaccard hub vs plan interviewees", {k: round(x["mean"], 3) for k, x in ov.items()})
    print("== fits by round", json.dumps({rep: {r: {q: [round(y, 3) for y in v] for q, v in d.items()} for r, d in f.items()} for rep, f in fits.items()}))


if __name__ == "__main__":
    main()
