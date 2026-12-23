"""Summarise ablation jobs against results/ablation/prereg.json blocks "AB"/"WR".  python summ_ab.py
Reused from survey-share jobs.jsonl (same oracle, L(empty) and scoring draws at R = 1.0): full MAP-pooled, observed-only, MAP-alone."""
import os, json
import numpy as np
from summ_budget import vboot
import m3  # noqa: F401
from vmodel import village

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "ablation")
SS = os.path.join(HERE, "results", "survey_share")
VAR = ["no-caste", "no-features", "density-only"]
R3 = ["0.8", "1.0", "1.5"]
BUD = (5, 10, 15)


def mci(rows, f):
    vals = [y for y in map(f, rows) if y is not None]
    return dict(mean=float(np.mean(vals)), se=vboot(rows, f), n=len(vals))


def main():
    SJ = {(r["v"], r["rep"]): r for r in map(json.loads, open(os.path.join(SS, "jobs.jsonl")))}
    rows = [json.loads(l) for l in open(os.path.join(OUT, "jobs.jsonl"))]
    for x in rows:
        x["old"] = SJ[(x["v"], x["rep"])]

    def lo_den(x, Rt, K):
        lo = (x["old"]["arms"]["oracle"] if Rt == "1.0" else x["oracle"][Rt])["scores"][K]["mean"]
        e = x["old"]["empty"]["mean"] if Rt == "1.0" else x["empty"][Rt]["mean"]
        return lo, e - lo

    def r_scores(x, sc, Rt="1.0", bi=1):
        K = str(x["Ks"][bi])
        lo, den = lo_den(x, Rt, K)
        return None if den <= 0 else (sc[K]["mean"] - lo) / den

    def armsc(x, st, arm):
        if arm in ("full", "observed", "alone"):
            a = {"full": "MAP-pooled", "observed": "observed", "alone": "MAP-alone"}[arm]
            return x["old"]["arms"][st][a]["scores"] if a in x["old"]["arms"][st] else None
        return x["A"][st][arm]["scores"]

    def rA(x, st, arm, bi=1):
        s = armsc(x, st, arm)
        return None if s is None else r_scores(x, s, "1.0", bi)

    def rB(x, arm, Rp, Rt, bi=1):
        return r_scores(x, x["B"][f"{arm}|{float(Rp)}"]["scores"][Rt], Rt, bi)

    S = dict(n_jobs=len(rows))
    A = {}
    for bi, b in enumerate(BUD):
        for st in ("0", "10", "20"):
            for arm in ["full", "Ek-rank"] + VAR + (["observed", "alone"] if st != "0" else []):
                A[f"b{b}|{st}|{arm}"] = mci(rows, lambda x, st=st, arm=arm, bi=bi: rA(x, st, arm, bi))
    S["A"] = A
    dA = lambda st, arm, ref="full": mci(rows, lambda x: None if rA(x, st, arm) is None else rA(x, st, arm) - rA(x, st, ref))
    D = {f"{st}|{arm}-full": dA(st, arm) for st in ("0", "10", "20") for arm in ["Ek-rank"] + VAR + (["observed", "alone"] if st != "0" else [])}
    D["10|observed-density-only"] = dA("10", "observed", "density-only")
    S["A_diff10"] = D
    B = {}
    for bi, b in enumerate(BUD):
        for arm in ("MAP-pooled", "observed"):
            for Rp in R3:
                for Rt in R3:
                    B[f"b{b}|{arm}|plan{Rp}|true{Rt}"] = mci(rows, lambda x, arm=arm, Rp=Rp, Rt=Rt, bi=bi: rB(x, arm, Rp, Rt, bi))
    S["B"] = B
    DB = {f"MAP|plan{Rp}|true{Rt}-matched": mci(rows, lambda x, Rp=Rp, Rt=Rt: rB(x, "MAP-pooled", Rp, Rt) - rB(x, "MAP-pooled", Rt, Rt))
          for Rt in R3 for Rp in R3 if Rp != Rt}
    for Rt in R3:
        DB[f"obs-matched|true{Rt}"] = mci(rows, lambda x, Rt=Rt: rB(x, "observed", Rt, Rt))
    S["B_diff10"] = DB
    m = lambda k: A[f"b10|{k}"]["mean"]
    V = {}
    V["AB1"] = {st: D[f"{st}|no-caste-full"] for st in ("10", "20")}
    V["AB1"]["holds"] = all(abs(V["AB1"][st]["mean"]) <= 0.010 for st in ("10", "20"))
    V["AB2"] = {st: D[f"{st}|no-features-full"] for st in ("0", "10")}
    V["AB2"]["holds"] = all(V["AB2"][st]["mean"] >= 0.020 for st in ("0", "10"))
    V["AB3"] = dict(full=m("10|full"), density_only=m("10|density-only"), observed=m("10|observed"))
    V["AB3"]["holds"] = bool(V["AB3"]["full"] < V["AB3"]["density_only"] < V["AB3"]["observed"])
    V["AB4"] = dict(diff=D["10|alone-full"], note="MAP-alone reused from survey-share jobs.jsonl")
    V["AB4"]["holds"] = V["AB4"]["diff"]["mean"] > 0
    V["AB5"] = {st: D[f"{st}|Ek-rank-full"] for st in ("10", "20")}
    V["AB5"]["holds"] = all(0 <= V["AB5"][st]["mean"] <= 0.03 for st in ("10", "20"))
    off = {k: v for k, v in DB.items() if k.startswith("MAP|")}
    V["WR1"] = dict(cells=off, max=max(v["mean"] for v in off.values()))
    V["WR1"]["holds"] = V["WR1"]["max"] <= 0.03
    V["WR2"] = {Rt: dict(worst_MAP=max(B[f"b10|MAP-pooled|plan{Rp}|true{Rt}"]["mean"] for Rp in R3),
                         observed_matched=B[f"b10|observed|plan{Rt}|true{Rt}"]["mean"]) for Rt in R3}
    V["WR2"]["holds"] = all(V["WR2"][Rt]["worst_MAP"] < V["WR2"][Rt]["observed_matched"] for Rt in R3)
    S["predictions"] = V
    S["verdicts"] = {k: "SUPPORTED" if v["holds"] else "NOT SUPPORTED" for k, v in V.items()}
    # descriptives: dosed true degree / village mean, overlap with the oracle's 10% picks (10% budget)
    Dg = {v: village(v)[0].sum(1) for v in {x["v"] for x in rows}}

    def order(x, st, arm):
        if arm in ("full", "observed", "alone"):
            a = {"full": "MAP-pooled", "observed": "observed", "alone": "MAP-alone"}[arm]
            return x["old"]["arms"][st][a]["order"] if a in x["old"]["arms"][st] else None
        return x["A"][st][arm]["order"]

    desc = {}
    for st in ("0", "10", "20"):
        for arm in ["full", "Ek-rank"] + VAR + (["observed", "alone"] if st != "0" else []):
            def dg(x, st=st, arm=arm):
                o = order(x, st, arm)
                return None if o is None else float(Dg[x["v"]][o[:x["Ks"][1]]].mean() / Dg[x["v"]].mean())

            def ov(x, st=st, arm=arm):
                o = order(x, st, arm)
                K = x["Ks"][1]
                return None if o is None else len(set(o[:K]) & set(x["old"]["arms"]["oracle"]["order"][:K])) / K
            desc[f"{st}|{arm}"] = dict(deg=mci(rows, dg), oracle_overlap=mci(rows, ov))
    desc["oracle"] = dict(deg=mci(rows, lambda x: float(Dg[x["v"]][x["old"]["arms"]["oracle"]["order"][:x["Ks"][1]]].mean() / Dg[x["v"]].mean())))
    S["descriptive"] = desc
    # Part D (rep 0): NUTS-pooled with round(0.2 n) vs survey-share's ceil 20% NUTS-pooled, same jobs
    r0 = [x for x in rows if x["rep"] == 0 and x.get("D")]
    if r0:
        S["D"] = dict(round=mci(r0, lambda x: r_scores(x, x["D"]["scores"])),
                      ceil_rep0=mci(r0, lambda x: r_scores(x, x["old"]["arms"]["20"]["NUTS-pooled"]["scores"])),
                      diff=mci(r0, lambda x: r_scores(x, x["D"]["scores"]) - r_scores(x, x["old"]["arms"]["20"]["NUTS-pooled"]["scores"])),
                      n_villages_round_ne_ceil=sum(1 for x in r0 if x["D"]["n_seen"] != x["D"]["n_seen_ceil"]))
    S["seconds"] = dict(total=sum(x["t"] for x in rows), max=max(x["t"] for x in rows))
    json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(json.dumps(dict(n_jobs=len(rows), verdicts=S["verdicts"]), indent=1))
    for b in BUD:
        print(f"\n== Part A, budget {b}%: regret (SE) at 0 / 10 / 20% surveys")
        for arm in ["full", "Ek-rank"] + VAR + ["observed", "alone"]:
            print("  ", arm.ljust(13), "".join((f"{A[k]['mean']:.3f} ({A[k]['se']:.3f})" if k in A else "      -").rjust(16)
                                              for k in [f"b{b}|{st}|{arm}" for st in ("0", "10", "20")]))
    print("\n== Part A differences, 10% budget")
    for k, x in D.items():
        print(f"  {k:28s} {x['mean']:+.3f} ({x['se']:.3f})")
    for b in BUD:
        print(f"\n== Part B, budget {b}%: rows R_true, columns R_plan 0.8 / 1.0 / 1.5")
        for arm in ("MAP-pooled", "observed"):
            print(" ", arm)
            for Rt in R3:
                print(f"    true {Rt}", "".join(f"{B[f'b{b}|{arm}|plan{Rp}|true{Rt}']['mean']:.3f} ({B[f'b{b}|{arm}|plan{Rp}|true{Rt}']['se']:.3f})".rjust(16) for Rp in R3))
    print("\n== Part B differences, 10% budget")
    for k, x in DB.items():
        print(f"  {k:28s} {x['mean']:+.3f} ({x['se']:.3f})")
    print("\n== predictions", json.dumps(V, indent=1))
    print("\n== descriptive (10% budget): dosed degree / village mean, overlap with oracle picks")
    for k, x in desc.items():
        print(f"  {k:22s} deg {x['deg']['mean']:.3f}" + (f"  overlap {x['oracle_overlap']['mean']:.3f}" if "oracle_overlap" in x else ""))
    if "D" in S:
        print("\n== Part D", json.dumps(S["D"], indent=1))


if __name__ == "__main__":
    main()
