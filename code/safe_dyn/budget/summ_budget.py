"""Summarise budget-M3 jobs against results/budget_M3/prereg.json.  python summ_budget.py"""
import os, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "budget_M3")
ARMS = ["MAP", "VI", "NUTS", "observed"]
LOSS = {"a": ("mean", "mean"), "b": ("bad", "bad")}       # loss -> (objective of the greedy run, score key)
NB = 2000


def vboot(rows, f):
    rng = np.random.default_rng(0)
    vs = sorted({r["v"] for r in rows})
    by = {v: [f(r) for r in rows if r["v"] == v] for v in vs}
    by = {v: [x for x in xs if x is not None] for v, xs in by.items()}
    vs = [v for v in vs if by[v]]
    st = [np.mean(np.concatenate([by[v] for v in rng.choice(vs, len(vs))])) for _ in range(NB)]
    return float(np.std(st))


def reg(r, arm, loss, K):
    obj, key = LOSS[loss]
    lo = r["arms"]["oracle"][obj]["scores"][K][key]
    la = r["arms"][arm][obj]["scores"][K][key]
    den = r["empty"][key] - lo
    return None if den <= 0 else (la - lo) / den


def raw(r, arm, loss, K):
    obj, key = LOSS[loss]
    return r["arms"][arm][obj]["scores"][K][key] - r["arms"]["oracle"][obj]["scores"][K][key]


def main():
    rows = [json.loads(l) for l in open(os.path.join(OUT, "jobs.jsonl"))]
    S = dict(n_jobs=len(rows))
    T = {}
    for R in (1.0, 1.2):
        U = [r for r in rows if r["R"] == R]
        for loss in ("a", "b"):
            for bi, b in enumerate((0.05, 0.10, 0.15)):
                Kf = lambda r: str(r["Ks"][bi])
                key = f"R{R}|{loss}|b{b}"
                T[key] = {}
                for arm in ARMS:
                    f = lambda r, arm=arm: reg(r, arm, loss, Kf(r))
                    vals = [f(r) for r in U]
                    ok = [x for x in vals if x is not None]
                    T[key][arm] = dict(r_mean=float(np.mean(ok)), r_se=vboot(U, f), n=len(ok), excluded=len(vals) - len(ok),
                                       raw_mean=float(np.mean([raw(r, arm, loss, Kf(r)) for r in U])))
                o, k_ = LOSS[loss]
                T[key]["oracle_L"] = float(np.mean([r["arms"]["oracle"][o]["scores"][Kf(r)][k_] for r in U]))
                T[key]["empty_L"] = float(np.mean([r["empty"][k_] for r in U]))
    S["table"] = T
    P = {}
    for R in (1.0, 1.2):
        U = [r for r in rows if r["R"] == R]
        K = lambda r: str(r["Ks"][1])
        d = lambda a, b: (lambda r: None if reg(r, a, "a", K(r)) is None else abs(reg(r, a, "a", K(r)) - reg(r, b, "a", K(r))))
        m1 = [x for x in map(d("NUTS", "MAP"), U) if x is not None]; m2 = [x for x in map(d("NUTS", "VI"), U) if x is not None]
        P[f"B1|R{R}"] = dict(nuts_map=float(np.mean(m1)), nuts_map_se=vboot(U, d("NUTS", "MAP")), nuts_vi=float(np.mean(m2)), nuts_vi_se=vboot(U, d("NUTS", "VI")),
                             holds=bool(np.mean(m1) <= 0.05 and np.mean(m2) <= 0.05))
        t = T[f"R{R}|a|b0.1"]
        P[f"B2|R{R}"] = dict(mean=t["NUTS"]["r_mean"], se=t["NUTS"]["r_se"], ci=[t["NUTS"]["r_mean"] - 1.96 * t["NUTS"]["r_se"], t["NUTS"]["r_mean"] + 1.96 * t["NUTS"]["r_se"]],
                             holds=bool(t["NUTS"]["r_mean"] - 1.96 * t["NUTS"]["r_se"] > 0))
        dd = lambda r: None if reg(r, "NUTS", "a", K(r)) is None else reg(r, "observed", "a", K(r)) - reg(r, "NUTS", "a", K(r))
        P[f"B3|R{R}"] = dict(nuts=t["NUTS"]["r_mean"], observed=t["observed"]["r_mean"], diff_obs_minus_nuts=float(np.mean([x for x in map(dd, U) if x is not None])),
                             se=vboot(U, dd), holds=bool(t["NUTS"]["r_mean"] < t["observed"]["r_mean"]))
    for k in ("B1", "B2", "B3"):
        P[k] = "SUPPORTED" if all(P[f"{k}|R{R}"]["holds"] for R in (1.0, 1.2)) else "NOT SUPPORTED"
    # descriptive: saturation of P(bad) at R = 1.2, regret by village size
    U = [r for r in rows if r["R"] == 1.2]
    S["pbad_R1.2_empty_mean"] = float(np.mean([r["empty"]["bad"] for r in U]))
    S["pbad_R1.2_oracle_b0.1"] = float(np.mean([r["arms"]["oracle"]["bad"]["scores"][str(r["Ks"][1])]["bad"] for r in U]))
    sz = {}
    for R in (1.0, 1.2):
        U = [r for r in rows if r["R"] == R]
        q = np.quantile([r["n"] for r in U], [1 / 3, 2 / 3])
        for g, (lo, hi) in {"small": (-1, q[0]), "mid": (q[0], q[1]), "large": (q[1], 1e9)}.items():
            W = [r for r in U if lo < r["n"] <= hi]
            vals = [reg(r, "NUTS", "a", str(r["Ks"][1])) for r in W]
            sz[f"R{R}|{g}"] = dict(n=len(W), r_nuts=float(np.mean([x for x in vals if x is not None])))
    S["r_by_size"] = sz
    S["predictions"] = P
    json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    for key, t in T.items():
        print(key, "L(empty)", round(t["empty_L"], 3), "L(oracle)", round(t["oracle_L"], 3),
              {a: (round(t[a]["r_mean"], 3), round(t[a]["r_se"], 3), round(t[a]["raw_mean"], 3), t[a]["excluded"]) for a in ARMS})
    print(json.dumps(P, indent=1)); print(sz, S["pbad_R1.2_empty_mean"], S["pbad_R1.2_oracle_b0.1"])


if __name__ == "__main__":
    main()
