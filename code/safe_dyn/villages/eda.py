"""Exploratory look at the Karnataka household networks, to choose a network model.

For each village: the household network is the union of the 12 relation types, restricted to
surveyed households (undirected, simple). Reports degree heterogeneity, caste structure and
clustering, then compares them with graphs simulated from two fitted models that use caste
as the blocks:
  SBM    : A_ij ~ Bernoulli(min(1, B[z_i, z_j]))       (no degree correction)
  DC-SBM : A_ij ~ Poisson(theta_i theta_j B[z_i, z_j]), binarised, theta and B the MLEs.

Usage: python -I eda.py <Raw_csv dir> <out dir>
"""
import csv
import json
import os
import sys

import numpy as np

RELS = ["visitgo", "visitcome", "rel", "nonrel", "borrowmoney", "lendmoney",
        "keroricego", "keroricecome", "giveadvice", "helpdecision", "medic", "templecompany"]


def load_village(raw, v):
    hh_caste = {}
    with open(os.path.join(raw, f"survey{v}.csv")) as f:
        for row in csv.reader(f):
            if not row or not row[0].strip():
                continue
            hh = int(float(row[0]))
            c = row[5].strip() if len(row) > 5 else ""
            c = int(float(c)) if c else -1
            if c in (888, 999):
                c = -1
            hh_caste.setdefault(hh, c if c != -1 else hh_caste.get(hh, -1))
    hhs = sorted(hh_caste)
    idx = {h: i for i, h in enumerate(hhs)}
    n = len(hhs)
    A = np.zeros((n, n), dtype=np.int8)
    for r in RELS:
        p = os.path.join(raw, f"{r}{v}.csv")
        if not os.path.exists(p):
            continue
        with open(p) as f:
            for row in csv.reader(f):
                vals = [int(float(x)) for x in row if x.strip() and float(x) > 0]
                if not vals:
                    continue
                a = vals[0] // 100
                for b in vals[1:]:
                    b //= 100
                    if a in idx and b in idx and a != b:
                        A[idx[a], idx[b]] = A[idx[b], idx[a]] = 1
    caste = np.array([hh_caste[h] for h in hhs])
    return A, caste


def stats(A):
    k = A.sum(1).astype(float)
    Af = A.astype(float)
    tri = np.trace(Af @ Af @ Af) / 6
    triples = (k * (k - 1) / 2).sum()
    return dict(n=len(k), meandeg=k.mean(), cv=k.std() / k.mean(),
                kappa=(k ** 2).mean() / k.mean(), maxratio=k.max() / k.mean(),
                trans=3 * tri / triples if triples else 0.0,
                isolated=int((k == 0).sum()))


def caste_stats(A, z):
    m = A.sum() / 2
    k = A.sum(1)
    same = (z[:, None] == z[None, :])
    within = (A * same).sum() / 2 / m
    exp = sum((k[z == c].sum() / (2 * m)) ** 2 for c in np.unique(z))
    return dict(within_frac=within, within_expected=exp,
                modularity=within - exp, ngroups=len(np.unique(z)))


def fit_and_sim(A, z, rng, reps=30):
    groups, zi = np.unique(z, return_inverse=True)
    K = len(groups)
    k = A.sum(1).astype(float)
    Z = np.eye(K)[zi]
    M = Z.T @ A @ Z                       # edge-end counts between groups
    kap = Z.T @ k                         # total degree per group
    nk = Z.sum(0)
    # SBM: probability per group pair
    pairs = np.outer(nk, nk) - np.diag(nk)
    P = np.where(pairs > 0, M / np.maximum(pairs, 1), 0)
    # DC-SBM MLE: theta_i = k_i / kappa_{z_i}, B = M
    theta = k / np.maximum(kap[zi], 1)
    out = {"sbm": [], "dcsbm": []}
    n = len(k)
    iu = np.triu_indices(n, 1)
    for _ in range(reps):
        for name in out:
            if name == "sbm":
                lam = P[zi][:, zi]
                S = (rng.random((n, n)) < np.clip(lam, 0, 1))
            else:
                lam = np.outer(theta, theta) * M[zi][:, zi]
                S = rng.poisson(lam) > 0
            G = np.zeros((n, n), dtype=np.int8)
            G[iu] = S[iu]
            G = G + G.T
            out[name].append(stats(G))
    return {m: {s: float(np.mean([d[s] for d in v])) for s in v[0]} for m, v in out.items()}


def main(raw, outdir):
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(0)
    villages = sorted({int(f[6:-4]) for f in os.listdir(raw) if f.startswith("survey")})
    rows = []
    for v in villages:
        A, z = load_village(raw, v)
        r = {"village": v, **stats(A), **caste_stats(A, z)}
        sims = fit_and_sim(A, z, rng)
        for m in sims:
            for s in ("cv", "kappa", "trans", "meandeg"):
                r[f"{m}_{s}"] = sims[m][s]
        rows.append(r)
    with open(os.path.join(outdir, "village_stats.json"), "w") as f:
        json.dump(rows, f, indent=1)

    def q(key):
        x = np.array([r[key] for r in rows])
        return f"{np.median(x):.3f} [{np.quantile(x, .1):.3f}, {np.quantile(x, .9):.3f}]"

    keys = ["n", "meandeg", "isolated", "cv", "kappa", "maxratio", "trans",
            "within_frac", "within_expected", "modularity", "ngroups",
            "sbm_cv", "dcsbm_cv", "sbm_kappa", "dcsbm_kappa", "sbm_trans", "dcsbm_trans",
            "sbm_meandeg", "dcsbm_meandeg"]
    lines = [f"{len(rows)} villages; median [10%, 90%] across villages"]
    lines += [f"{k:16s} {q(k)}" for k in keys]
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(outdir, "summary.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
