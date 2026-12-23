"""Cascade risk under posterior worlds: shared pieces (bond-percolation IC, CRN draws, greedy)."""
import os, sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "p4"))
from model import simulate, sbm_rates, observe  # noqa: E402

N, MEAN_DEG, CIN, COUT, THETA_SHAPE = 120, 8.0, 11.0, 5.0, 4.0
N_SEEDS_CASCADE = 3


def make_draws(n, R, rng):
    """Common random numbers: per draw r, a uniform for every dyad and a random seed set."""
    iu = np.triu_indices(n, 1)
    U = rng.random((R, len(iu[0])))
    S = np.array([rng.choice(n, N_SEEDS_CASCADE, replace=False) for _ in range(R)])
    return U, S


def live_edges(worlds, U, p):
    """worlds: (M, n, n) counts. Draw r uses world r % M. Undirected IC = bond percolation:
    a dyad with multiplicity a is live w.p. 1-(1-p)^a. Returns list of (rows, cols) arrays."""
    M, n = worlds.shape[0], worlds.shape[1]
    iu = np.triu_indices(n, 1)
    out = []
    for r in range(U.shape[0]):
        a = worlds[r % M][iu]
        live = U[r] < 1.0 - (1.0 - p) ** a
        out.append((iu[0][live], iu[1][live]))
    return out


def cascade_sizes(LE, S, n, removed=()):
    """Final infected count for each draw after deleting the `removed` nodes."""
    keep = np.ones(n, bool)
    keep[list(removed)] = False
    sizes = np.empty(len(LE))
    for r, (i, j) in enumerate(LE):
        m = keep[i] & keep[j]
        G = csr_matrix((np.ones(m.sum()), (i[m], j[m])), shape=(n, n))
        _, lab = connected_components(G, directed=False)
        sd = S[r][keep[S[r]]]
        if len(sd) == 0:
            sizes[r] = 0
            continue
        comps = np.unique(lab[sd])
        sizes[r] = np.isin(lab, comps).__and__(keep).sum()
    return sizes


def greedy(LE, S, n, cands, kmax, thresh, objective="bad"):
    """Greedy node immunisation. objective 'bad' = P(size > thresh), 'mean' = E size.
    Returns list of chosen sets for k = 1..kmax."""
    chosen, sets = [], []
    for _ in range(kmax):
        best, bv = None, np.inf
        for c in cands:
            if c in chosen:
                continue
            s = cascade_sizes(LE, S, n, chosen + [c])
            v = np.mean(s > thresh) + 1e-4 * np.mean(s) if objective == "bad" else np.mean(s)
            if v < bv:
                best, bv = c, v
        chosen = chosen + [best]
        sets.append(list(chosen))
    return sets
