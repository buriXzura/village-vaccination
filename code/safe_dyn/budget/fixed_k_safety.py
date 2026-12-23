"""Fixed-k safety check: does the full posterior choose safer households, or only more of them?

Pure re-analysis of saved jobs; no fitting or simulation. Every safety job stores, per R, the planner's
greedy order and `truth` = true P(outbreak > 25%) after removing the first k households, k = 1..KMAX,
evaluated on the true network with the same evaluation seeds for every arm ([v, rep, 10R, 2, 0, 20]).

Two decompositions, paired by (village, rep, R), 20% random surveys:
  placement: unsafe(arm's order at k_ref) - unsafe(ref order at k_ref)   [same count, different households]
  count:     unsafe(ref order at k_arm)   - unsafe(ref order at k_ref)   [same households' order, different count]
with ref = M4-NUTS. Also mean true P(bad) and unsafe share at every common k.
Caveat: all arms pick from the same NCAND candidates (top observed degree), so placement can only differ
within that pool.
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "fixed_k_safety")
UNSAFE = 0.12


def load():
    paths = {}  # (arm, v, rep, R) -> dict(truth=list, k=int)
    for r in map(json.loads, open(os.path.join(RES, "safety_m3", "jobs.jsonl"))):
        for arm in ("M3-NUTS", "M3-MAP", "observed", "oracle"):
            a = r["arm"][arm]
            paths[(arm, r["v"], r["rep"], str(r["R"]))] = dict(truth=a["truth"], k=a["k"])
    for r in map(json.loads, open(os.path.join(RES, "m4", "jobs_full.jsonl"))):
        for R, a in r["safety"].items():
            paths[("M4-NUTS", r["v"], r["rep"], R)] = dict(truth=a["truth"], k=a["k"])
    for r in map(json.loads, open(os.path.join(RES, "m4_fill", "jobs.jsonl"))):
        if abs(r["share"] - 0.2) > 1e-9 or r["arm"] not in ("M4-MAP", "M4-plug"):
            continue
        for R, a in r["safety"].items():
            paths[(r["arm"], r["v"], r["rep"], R)] = dict(truth=a["truth"], k=a["k"])
    return paths


def mse(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


def main():
    os.makedirs(OUT, exist_ok=True)
    P = load()
    arms = ["observed", "M3-MAP", "M3-NUTS", "M4-plug", "M4-MAP", "M4-NUTS", "oracle"]
    keys = sorted({k[1:] for k in P if k[0] == "M4-NUTS"})
    keys = [k for k in keys if all((a,) + k in P for a in arms)]
    tru = lambda a, key, k: P[(a,) + key]["truth"][k - 1]
    out = dict(n_rows=len(keys), arms=arms)

    # 1. mean true P(bad) and unsafe share at each common k
    byk = {}
    for k in (1, 2, 3, 5, 8, 10, 15):
        byk[k] = {a: dict(p_bad=mse([tru(a, key, k) for key in keys]),
                          unsafe=mse([tru(a, key, k) > UNSAFE for key in keys])) for a in arms}
        byk[k]["diff_vs_M4-NUTS_p_bad"] = {a: mse([tru(a, key, k) - tru("M4-NUTS", key, k) for key in keys])
                                          for a in arms if a != "M4-NUTS"}
    out["by_k"] = byk

    # 2. own-k unsafe (reproduces the published table) and the count/placement split
    dec = {}
    for a in arms:
        ka = lambda key: P[(a,) + key]["k"]
        kr = lambda key: P[("M4-NUTS",) + key]["k"]
        own = [tru(a, key, ka(key)) > UNSAFE for key in keys]
        ref = [tru("M4-NUTS", key, kr(key)) > UNSAFE for key in keys]
        place = [(tru(a, key, kr(key)) > UNSAFE) - (tru("M4-NUTS", key, kr(key)) > UNSAFE) for key in keys]
        count = [(tru("M4-NUTS", key, ka(key)) > UNSAFE) - (tru("M4-NUTS", key, kr(key)) > UNSAFE) for key in keys]
        place_p = [tru(a, key, kr(key)) - tru("M4-NUTS", key, kr(key)) for key in keys]
        dec[a] = dict(unsafe_own_k=mse(own), mean_k=mse([ka(key) for key in keys]),
                      total_gap_vs_M4NUTS=mse(np.array(own, float) - np.array(ref, float)),
                      placement_unsafe=mse(place), count_unsafe=mse(count), placement_p_bad=mse(place_p))
    out["decomposition_ref_M4-NUTS"] = dec
    for R in ("1.0", "1.2"):
        ks = [k for k in keys if k[2] == R]
        out[f"placement_p_bad_R{R}"] = {a: mse([tru(a, key, P[("M4-NUTS",) + key]["k"]) -
                                                tru("M4-NUTS", key, P[("M4-NUTS",) + key]["k"]) for key in ks])
                                       for a in arms if a != "M4-NUTS"}
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)

    f = lambda t: f"{t[0]:+.3f} ({t[1]:.3f})"
    print(f"rows {len(keys)} (68 villages x 2 reps x 2 R)")
    print("\nunsafe share at a COMMON k (same number of doses for everyone):")
    print("k   " + "  ".join(f"{a:>9s}" for a in arms))
    for k, d in byk.items():
        print(f"{k:<3d} " + "  ".join(f"{d[a]['unsafe'][0]:9.3f}" for a in arms))
    print("\nmean true P(bad) at common k:")
    for k, d in byk.items():
        print(f"{k:<3d} " + "  ".join(f"{d[a]['p_bad'][0]:9.3f}" for a in arms))
    print("\nsplit of each arm's unsafe gap vs M4-NUTS (own k):  total = placement + count (+ interaction)")
    for a, d in dec.items():
        print(f"{a:9s} unsafe {d['unsafe_own_k'][0]:.3f}  k {d['mean_k'][0]:5.2f}  total {f(d['total_gap_vs_M4NUTS'])}"
              f"  placement {f(d['placement_unsafe'])}  count {f(d['count_unsafe'])}  placement dP {f(d['placement_p_bad'])}")


if __name__ == "__main__":
    main()
