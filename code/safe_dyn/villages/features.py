"""Model v2 step 0 (spec-village-v2-2026-11-30.md): reference-coded binary household features, aligned with
vmodel.village(v) order (sorted hhid). Columns of F (in order):
  leader, born, educ_mid, educ_high, rooms_2, rooms_3p, caste_<k> for each non-reference caste group.
Reference: not leader, not born, lowest education tertile, 1 room, OBC.
Education: household max on the README scale (1-9 standard, 10 SSLC, 11-12 PUC, 13-15 degree/diploma; 16 none -> 0);
bins at the pooled tertiles over all 75 villages' households. Caste: codes 1 SC, 2 ST, 3 OBC, 4 General, 5 Muslim,
6 Roman Catholic; groups with < 5% of all households, and missing caste, merged into 'other'.
Run: python features.py   (writes results/v2/features.json)"""
import csv, json, os
import numpy as np
from vmodel import RAW
from eda import load_village
from v1a import surveyed_villages

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "v2")
CASTE_NAME = {1: "SC", 2: "ST", 3: "OBC", 4: "General", 5: "Muslim", 6: "RomanCatholic", -1: "missing"}


def raw_household(v):
    """Per household (sorted hhid): leader, born, max education (ordinal, none = 0), rooms (nan if missing), caste code."""
    hh = {}
    for r in csv.reader(open(os.path.join(RAW, f"survey{v}.csv"))):
        if not r or not r[0].strip():
            continue
        d = hh.setdefault(int(float(r[0])), dict(born=0, educ=0))
        if len(r) > 4 and r[4].strip() and int(float(r[4])) == 1:
            d["born"] = 1
        if len(r) > 3 and r[3].strip():
            e = int(float(r[3]))
            d["educ"] = max(d["educ"], 0 if (e >= 16 or e <= 0) else e)
    leaders = {int(float(r[0])) for r in csv.reader(open(os.path.join(RAW, f"localleader{v}.csv"))) if r and r[0].strip()}
    rooms = {}
    txt = open(os.path.join(RAW, f"gps{v}.csv"), newline="").read().replace("\r\n", "\n").replace("\r", "\n")
    for line in txt.split("\n"):
        f = line.split(",")
        if len(f) > 3 and f[0].strip() and f[3].strip():
            rooms[int(float(f[0]))] = float(f[3])
    hhs = sorted(hh)
    _, caste = load_village(RAW, v)
    assert len(caste) == len(hhs)
    return dict(leader=np.array([float(h in leaders) for h in hhs]), born=np.array([float(hh[h]["born"]) for h in hhs]),
                educ=np.array([hh[h]["educ"] for h in hhs], float), rooms=np.array([rooms.get(h, np.nan) for h in hhs]),
                caste=np.array(caste, int))


def build(villages=None):
    vs = villages or surveyed_villages()
    R = {v: raw_household(v) for v in vs}
    alle = np.concatenate([R[v]["educ"] for v in vs])
    t1, t2 = np.quantile(alle, [1 / 3, 2 / 3])
    allc = np.concatenate([R[v]["caste"] for v in vs])
    share = {c: float(np.mean(allc == c)) for c in np.unique(allc)}
    keep = sorted(c for c, s in share.items() if s >= 0.05 and c not in (-1, 3))
    groups = ["OBC"] + [CASTE_NAME[c] for c in keep] + (["other"] if any(c not in keep + [3] for c in share) else [])
    names = ["leader", "born", "educ_mid", "educ_high", "rooms_2", "rooms_3p"] + [f"caste_{g}" for g in groups[1:]]
    feats, meta = {}, {}
    for v in vs:
        d = R[v]
        miss = np.isnan(d["rooms"])
        rm = d["rooms"].copy(); rm[miss] = np.median(d["rooms"][~miss]) if (~miss).any() else 1.0
        cg = np.array([0 if c == 3 else (1 + keep.index(c) if c in keep else len(groups) - 1) for c in d["caste"]])
        F = np.column_stack([d["leader"], d["born"], (d["educ"] > t1) & (d["educ"] <= t2), d["educ"] > t2,
                             rm == 2, rm >= 3] + [cg == g for g in range(1, len(groups))]).astype(float)
        feats[v] = (F, cg)
        meta[v] = dict(n=len(F), n_rooms_imputed=int(miss.sum()), caste_counts={groups[g]: int((cg == g).sum()) for g in range(len(groups))},
                       col_counts={nm: int(F[:, j].sum()) for j, nm in enumerate(names)})
    info = dict(names=names, F=len(names), caste_groups=groups, K=len(groups), educ_tertiles=[float(t1), float(t2)],
                caste_share_all={CASTE_NAME.get(int(c), str(c)): s for c, s in share.items()},
                n_households=int(len(allc)), n_villages=len(vs), rooms_imputed_total=int(sum(m["n_rooms_imputed"] for m in meta.values())),
                per_village=meta)
    return feats, info


_CACHE = {}


def features(v):
    """(F (n, F) float, caste group (n,) int with 0 = OBC) for village v."""
    if not _CACHE:
        f, info = build()
        _CACHE.update(f); _CACHE["info"] = info
    return _CACHE[v]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    _, info = build()
    json.dump(info, open(os.path.join(OUT, "features.json"), "w"), indent=1)
    print({k: v for k, v in info.items() if k != "per_village"})
