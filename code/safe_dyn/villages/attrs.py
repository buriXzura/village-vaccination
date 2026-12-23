"""Household attributes for fast-loop idea B, aligned with vmodel.village(v) order (sorted hhid from survey<v>.csv).
Columns: leader, born_in_village (any member), max_educ_bin, rooms, n_surveyed_members. Raw, not centred."""
import csv, os
import numpy as np
from vmodel import RAW

COLS = ["leader", "born", "educ", "rooms", "members"]


def educ_bin(e):
    """README: 1-9 standard, 10 SSLC, 11-12 PUC, 13-15 degree/diploma, 16 none. Bins 0 none, 1 std 1-7, 2 std 8-10, 3 >= PUC."""
    if e in (16, 0) or e > 16:
        return 0
    if e <= 7:
        return 1
    if e <= 10:
        return 2
    return 3


def household_attrs(v):
    rows = [r for r in csv.reader(open(os.path.join(RAW, f"survey{v}.csv"))) if r and r[0].strip()]
    hh = {}
    for r in rows:
        h = int(float(r[0]))
        d = hh.setdefault(h, dict(born=0, educ=0, members=0))
        d["members"] += 1
        if len(r) > 4 and r[4].strip() and int(float(r[4])) == 1:
            d["born"] = 1
        if len(r) > 3 and r[3].strip():
            d["educ"] = max(d["educ"], educ_bin(int(float(r[3]))))
    leaders = set()
    for r in csv.reader(open(os.path.join(RAW, f"localleader{v}.csv"))):
        if r and r[0].strip():
            leaders.add(int(float(r[0])))
    rooms = {}
    txt = open(os.path.join(RAW, f"gps{v}.csv"), newline="").read().replace("\r\n", "\n").replace("\r", "\n")
    for line in txt.split("\n"):
        f = line.split(",")
        if len(f) > 3 and f[0].strip() and f[3].strip():
            rooms[int(float(f[0]))] = float(f[3])
    hhs = sorted(hh)
    med = float(np.median([rooms[h] for h in hhs if h in rooms])) if rooms else 0.0
    X = np.array([[float(h in leaders), hh[h]["born"], hh[h]["educ"], rooms.get(h, med), hh[h]["members"]] for h in hhs])
    return X, dict(n_missing_rooms=int(sum(h not in rooms for h in hhs)), n_leaders=int(sum(h in leaders for h in hhs)))


def centred(v):
    X, _ = household_attrs(v)
    return X - X.mean(0)


def glm_offset(villages, iters=50):
    """Poisson GLM on true degree: log E k_i = log(mean k of village) + beta . (x_i - xbar_v). Newton/IRLS.
    Used only for B' (diagnostic upper bound), on villages outside the dev set."""
    from vmodel import village
    Xs, ks, offs = [], [], []
    for v in villages:
        A, _ = village(v)
        k = A.sum(1).astype(float)
        Xs.append(centred(v)); ks.append(k); offs.append(np.full(len(k), np.log(k.mean())))
    X, k, off = np.vstack(Xs), np.concatenate(ks), np.concatenate(offs)
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = np.exp(off + X @ b)
        b_new = b + np.linalg.solve(X.T @ (mu[:, None] * X), X.T @ (k - mu))
        if np.max(np.abs(b_new - b)) < 1e-10:
            b = b_new; break
        b = b_new
    mu = np.exp(off + X @ b)
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ (mu[:, None] * X))))
    return b, se, int(len(k))
