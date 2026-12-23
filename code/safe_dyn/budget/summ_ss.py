"""Summarise survey-share jobs against results/survey_share/prereg.json block "SS".  python summ_ss.py [pilot]"""
import os, sys, json
import numpy as np
from summ_budget import vboot

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "survey_share")
ST = ["0", "5", "10", "20", "40"]
SPOS = ["5", "10", "20", "40"]
MODEL = ["NUTS-pooled", "MAP-pooled", "NUTS-alone", "MAP-alone"]
CELL = MODEL + ["observed", "blind", "acq-survey"]
FIXED = ["random", "acq-ask"]


def L(r, arm, st, bi, key="mean"):
    """Loss of arm at share st and budget index bi (mean over the 20 draws for random-draw arms). None if not run."""
    K = str(r["Ks"][bi])
    x = r["arms"][arm] if arm in FIXED or arm == "oracle" else r["arms"][st].get(arm)
    if x is None:
        return None
    if "orders" in x:
        return float(np.mean([s[K][key] for s in x["scores"]]))
    return x["scores"][K][key]


def reg(r, arm, st, bi):
    la = L(r, arm, st, bi)
    if la is None:
        return None
    lo = L(r, "oracle", st, bi)
    den = r["empty"]["mean"] - lo
    return None if den <= 0 else (la - lo) / den


def mci(rows, f):
    vals = [x for x in map(f, rows) if x is not None]
    if not vals:
        return None
    m, se = float(np.mean(vals)), vboot(rows, f)
    return dict(mean=m, se=se, n=len(vals))


def nonint(r, arm, st, bi):
    seen = set(r["seen"][st])
    K = r["Ks"][bi]
    x = r["arms"][arm] if arm in FIXED or arm == "oracle" else r["arms"][st].get(arm)
    if x is None:
        return None
    ords = x["orders"] if "orders" in x else [x["order"]]
    return float(np.mean([np.mean([i not in seen for i in o[:K]]) for o in ords]))


def main(pilot=False):
    rows = [json.loads(l) for l in open(os.path.join(OUT, "pilot.jsonl" if pilot else "jobs.jsonl"))]
    S = dict(n_jobs=len(rows), excluded_den_le_0=int(sum(r["empty"]["mean"] - L(r, "oracle", "10", 1) <= 0 for r in rows)))
    T = {}
    for bi, b in enumerate((5, 10, 15)):
        for st in ST:
            for a in CELL + FIXED + ["oracle"]:
                m = mci(rows, lambda r, a=a, st=st, bi=bi: reg(r, a, st, bi))
                if m is not None:
                    T[f"b{b}|s{st}|{a}"] = m
    S["regret"] = T
    d = lambda a, c, st, bi=1: (lambda r: None if reg(r, a, st, bi) is None or reg(r, c, st, bi) is None else reg(r, a, st, bi) - reg(r, c, st, bi))
    D = {}
    for st in ST:
        for a, c in (("observed", "NUTS-pooled"), ("NUTS-alone", "NUTS-pooled"), ("MAP-pooled", "NUTS-pooled"), ("MAP-alone", "NUTS-alone"),
                     ("acq-ask", "NUTS-pooled"), ("acq-survey", "NUTS-pooled"), ("random", "NUTS-pooled"), ("blind", "NUTS-pooled"),
                     ("MAP-alone", "MAP-pooled")):
            m = mci(rows, d(a, c, st))
            if m is not None:
                D[f"s{st}|{a}-{c}"] = m
    S["diff10"] = D
    g = lambda k: D[k]["mean"]
    r10 = lambda st, a: T[f"b10|s{st}|{a}"]["mean"]
    V = {}
    V["S1"] = dict(per_s={st: dict(obs=r10(st, "observed"), nuts=r10(st, "NUTS-pooled")) for st in SPOS},
                   diff5=g("s5|observed-NUTS-pooled"), diff20=g("s20|observed-NUTS-pooled"))
    V["S1"]["holds"] = bool(all(x["nuts"] < x["obs"] for x in V["S1"]["per_s"].values()) and V["S1"]["diff5"] > V["S1"]["diff20"])
    V["S2"] = dict(diff5=g("s5|NUTS-alone-NUTS-pooled"), diff10=g("s10|NUTS-alone-NUTS-pooled"), diff40=g("s40|NUTS-alone-NUTS-pooled"))
    V["S2"]["holds"] = bool(V["S2"]["diff5"] > 0 and V["S2"]["diff10"] > 0 and V["S2"]["diff5"] > V["S2"]["diff40"])
    V["S3"] = dict(nuts=r10("0", "NUTS-pooled"), random=T["b10|s0|random"]["mean"])
    V["S3"]["holds"] = bool(V["S3"]["nuts"] < V["S3"]["random"])
    V["S4"] = dict(ask={st: (r10(st, "NUTS-pooled"), T[f"b10|s{st}|acq-ask"]["mean"]) for st in ("10", "20")},
                   survey={st: (r10(st, "NUTS-pooled"), r10(st, "acq-survey")) for st in SPOS})
    V["S4"]["holds"] = bool(all(a < b for a, b in V["S4"]["ask"].values()) and all(a < b for a, b in V["S4"]["survey"].values()))
    V["S5"] = dict(map_minus_nuts_s0=g("s0|MAP-pooled-NUTS-pooled"))
    V["S5"]["holds"] = bool(V["S5"]["map_minus_nuts_s0"] > 0.02)
    S["predictions"] = V
    S["verdicts"] = {k: "SUPPORTED" if V[k]["holds"] else "NOT SUPPORTED" for k in V}
    S["C1_nonint10"] = {f"s{st}|{a}": mci(rows, lambda r, a=a, st=st: nonint(r, a, st, 1))
                        for st in SPOS for a in CELL + FIXED + ["oracle"]}
    S["acq_ask_deg"] = dict(picks=float(np.mean([r["acq_ask_deg"]["picks"] for r in rows])), village=float(np.mean([r["acq_ask_deg"]["village"] for r in rows])))
    S["acq_survey_fallback"] = {st: float(np.mean([np.mean(r["arms"][st]["acq-survey"]["fallback"]) for r in rows])) for st in SPOS}
    json.dump(S, open(os.path.join(OUT, "summary_pilot.json" if pilot else "summary.json"), "w"), indent=1)
    print(json.dumps(dict(n_jobs=S["n_jobs"], excluded=S["excluded_den_le_0"], verdicts=S["verdicts"]), indent=1))
    if pilot:
        return
    for bi, b in enumerate((5, 10, 15)):
        print(f"\n== budget {b}%: regret (SE)")
        print("arm".ljust(13) + "".join(f"s={st}%".rjust(16) for st in ST))
        for a in CELL + FIXED:
            print(a.ljust(13) + "".join((f"{T[k]['mean']:.3f} ({T[k]['se']:.3f})" if (k := f"b{b}|s{st}|{a}") in T else "-").rjust(16) for st in ST))
    print("\n== differences at 10% (mean, SE)")
    for k, m in D.items():
        print(f"  {k:36s} {m['mean']:+.3f} ({m['se']:.3f})")
    print("\n== predictions", json.dumps(V, indent=1))
    print("\n== C1 non-interviewee share at 10%")
    for k, m in S["C1_nonint10"].items():
        if m:
            print(f"  {k:24s} {m['mean']:.3f}")
    print("acq-ask deg", S["acq_ask_deg"], "acq-survey fallback", S["acq_survey_fallback"])


if __name__ == "__main__":
    main(len(sys.argv) > 1 and sys.argv[1] == "pilot")
