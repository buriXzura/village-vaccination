"""Village model v0 (ideas/village-model-v0-math.md): person+friend sampling, fixed-caste DC-SBM,
collapsed Gibbs over (theta, B) using seen pairs only, and the planning worlds for rungs 0-3."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eda import load_village  # noqa: E402

RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
                   "data", "raw", "karnataka", "2010-0760_Data", "Data", "Raw_csv")


def village(v):
    """True network (binary, symmetric) and caste labels recoded 0..K-1."""
    A, caste = load_village(RAW, v)
    _, z = np.unique(caste, return_inverse=True)
    return A.astype(np.int64), z


def kappa(A):
    k = A.sum(1).astype(float)
    return (k ** 2).mean() / k.mean()


def person_friend_sample(A, f, rng):
    """Interview a random household, then a random (revealed) friend of it; repeat until a
    fraction f is interviewed. Returns boolean interviewed vector and seen-pair mask O."""
    n = len(A)
    target = int(round(f * n))
    seen = np.zeros(n, bool)
    while seen.sum() < target:
        u = rng.choice(np.flatnonzero(~seen))
        seen[u] = True
        if seen.sum() >= target:
            break
        fr = np.flatnonzero((A[u] > 0) & ~seen)
        if len(fr):
            seen[rng.choice(fr)] = True
    O = seen[:, None] | seen[None, :]
    np.fill_diagonal(O, False)
    return seen, O


def hyper(A, seen, O):
    """v0 hyperparameters from the sample only. a: moment match of interviewee degrees,
    1/a = CV^2 - 1/mean. c, d: B ~ Gamma(1, n/meandeg) (prior mean degree ~ interviewee mean)."""
    k = A[seen].sum(1).astype(float)
    m = k.mean()
    inv_a = max(k.var() / m ** 2 - 1.0 / m, 1.0 / 20)
    a = float(np.clip(1.0 / inv_a, 0.5, 20.0))
    n = len(A)
    return dict(a=a, c=1.0, d=n / m)


def gibbs_collapsed(A, O, z, hp, n_iter, burn, thin, rng):
    """Collapsed Gibbs (hidden ties summed out). Returns arrays theta (S, n), B (S, K, K)."""
    n, K = len(A), z.max() + 1
    Ms = O.astype(float)
    AS = np.where(O, A, 0).astype(float)
    Z = np.eye(K)[z]
    E = Z.T @ AS @ Z
    E[np.diag_indices(K)] /= 2                     # seen tie count per block (unordered pairs)
    ks = AS.sum(1)
    a, c, d = hp["a"], hp["c"], hp["d"]
    th = np.ones(n)
    B = np.full((K, K), ks.mean() / max(n * 0.36, 1))
    TH, BB = [], []
    for it in range(n_iter):
        Bz = B[z][:, z]
        for i in range(n):
            rate = a + Ms[i] @ (th * Bz[i])
            th[i] = rng.gamma(a + ks[i], 1.0 / rate)
        P = Ms * np.outer(th, th)
        T = Z.T @ P @ Z
        T[np.diag_indices(K)] /= 2
        iu = np.triu_indices(K)
        Bu = rng.gamma(c + E[iu], 1.0 / (d + T[iu]))
        B = np.zeros((K, K))
        B[iu] = Bu
        B = B + B.T - np.diag(np.diag(B))
        if it >= burn and (it - burn) % thin == 0:
            TH.append(th.copy())
            BB.append(B.copy())
    return np.array(TH), np.array(BB)


def rate_matrix(th, B, z):
    return np.outer(th, th) * B[z][:, z]


def elbo(A, O, z, hp, collapsed, al, be, sB, rB, rho):
    """ELBO of the CAVI fit (closed form; Poisson log y! = 0 since ties are binary). For the standard
    (augmented) variant the hidden-tie terms are E_q[log p(A_H|lam)] - E_q[log q(A_H)]
    = rho (E log lam - log rho) + rho - E lam  (the E log A! terms cancel)."""
    from scipy.special import digamma, gammaln
    n, K = len(A), z.max() + 1
    a, c, d = hp["a"], hp["c"], hp["d"]
    iu = np.triu_indices(n, 1)
    ku = np.triu_indices(K)
    Eth, Elth = al / be, digamma(al) - np.log(be)
    EB, ElB = sB / rB, digamma(sB) - np.log(rB)
    Elam = (np.outer(Eth, Eth) * EB[z][:, z])[iu]
    Ellam = (Elth[:, None] + Elth[None, :] + ElB[z][:, z])[iu]
    S = O[iu]
    y = A[iu][S].astype(float)
    L = np.sum(y * Ellam[S] - Elam[S])
    if not collapsed:
        r = rho[iu][~S]
        L += np.sum(r * (Ellam[~S] - np.log(r)) + r - Elam[~S])
    L += np.sum(a * np.log(a) - gammaln(a) + (a - 1) * Elth - a * Eth)
    L -= np.sum(al * np.log(be) - gammaln(al) + (al - 1) * Elth - be * Eth)
    sb, rb, eb, elb = sB[ku], rB[ku], EB[ku], ElB[ku]
    L += np.sum(c * np.log(d) - gammaln(c) + (c - 1) * elb - d * eb)
    L -= np.sum(sb * np.log(rb) - gammaln(sb) + (sb - 1) * elb - rb * eb)
    return float(L)


def cavi_fixed(A, O, z, hp, collapsed, n_iter=300, tol=1e-7, trace=False):
    """Mean-field CAVI for model v0 (math file section 5).
    collapsed=False: q(theta) q(B) q(A_H), hidden ties imputed at rho = exp(E log lambda) (standard).
    collapsed=True : q(theta) q(B) on the seen pairs only (section 5b); no hidden-tie factors.
    Returns dict with Gamma params (al, be) for theta, (sB, rB) for B, and rho (hidden-tie rates).
    trace=True also returns the ELBO after every sweep ('elbo') and 'converged' (False = hit n_iter);
    the fit itself is unchanged."""
    from scipy.special import digamma
    n, K = len(A), z.max() + 1
    a, c, d = hp["a"], hp["c"], hp["d"]
    Z = np.eye(K)[z]
    off = ~np.eye(n, dtype=bool)
    Ms = (O & off).astype(float) if collapsed else off.astype(float)
    AS = np.where(O, A, 0).astype(float)
    H = ~O & off
    al, be = np.full(n, a), np.full(n, a)
    ks = AS.sum(1)
    sB = np.full((K, K), 1.0)
    rB = np.full((K, K), n * 0.36 / max(ks.mean(), 1e-9))
    rho = np.zeros((n, n))
    iu = np.triu_indices(K)
    prev, tr, conv = None, [], False
    for it in range(n_iter):
        EB, ElB = sB / rB, digamma(sB) - np.log(rB)
        Es = AS + (0 if collapsed else rho * H)
        EBz = EB[z][:, z]
        for i in range(n):                         # coordinate updates of q(theta_i)
            Eth = al / be
            al[i] = a + Es[i].sum()
            be[i] = a + Ms[i] @ (Eth * EBz[i])
        Eth = al / be
        Ecnt = Z.T @ Es @ Z
        P = Ms * np.outer(Eth, Eth)
        T = Z.T @ P @ Z
        Ecnt[np.diag_indices(K)] /= 2
        T[np.diag_indices(K)] /= 2
        sBu, rBu = c + Ecnt[iu], d + T[iu]
        sB, rB = np.zeros((K, K)), np.zeros((K, K))
        sB[iu], rB[iu] = sBu, rBu
        sB = sB + sB.T - np.diag(np.diag(sB))
        rB = rB + rB.T - np.diag(np.diag(rB))
        if not collapsed:
            Elth = digamma(al) - np.log(be)
            ElB = digamma(sB) - np.log(rB)
            rho = np.exp(Elth[:, None] + Elth[None, :] + ElB[z][:, z])
        if trace:
            tr.append(elbo(A, O, z, hp, collapsed, al, be, sB, rB, rho))
        cur = np.concatenate([al / be, (sB / rB)[iu]])
        if prev is not None and np.max(np.abs(cur - prev) / (np.abs(prev) + 1e-12)) < tol:
            conv = True
            break
        prev = cur
    out = dict(al=al, be=be, sB=sB, rB=rB, rho=rho, iters=it + 1)
    if trace:
        out.update(elbo=tr, converged=conv)
    return out


def vi_worlds(A, O, z, fit, kind, M, rng):
    """kind 'indep': hidden ties ~ Pois(rho) independently (standard mean-field worlds).
    kind 'hier' : theta ~ q, B ~ q, then hidden ties ~ Pois(lambda) (hierarchical worlds)."""
    n = len(A)
    AS = np.where(O, A, 0).astype(float)
    iu = np.triu_indices(n, 1)
    Hu = ~O[iu]
    K = z.max() + 1
    ku = np.triu_indices(K)
    out = np.empty((M, n, n))
    for m in range(M):
        if kind == "indep":
            lam = fit["rho"]
        else:
            th = rng.gamma(fit["al"], 1.0 / fit["be"])
            Bu = rng.gamma(fit["sB"][ku], 1.0 / fit["rB"][ku])
            B = np.zeros((K, K))
            B[ku] = Bu
            B = B + B.T - np.diag(np.diag(B))
            lam = rate_matrix(th, B, z)
        hu = np.zeros(len(iu[0]))
        hu[Hu] = rng.poisson(lam[iu][Hu])
        W = np.zeros((n, n))
        W[iu] = hu
        out[m] = AS + W + W.T
    return out


def worlds(A, O, z, TH, BB, rung, M, rng, p=None):
    """Planning networks (M, n, n) as tie multiplicities (fractional allowed; live prob 1-(1-p)^a).
    rung 0: seen ties only. rung 1: seen + expected-weight hidden ties at posterior-mean params;
    if p is given, the weight is rescaled so the live probability is 1-exp(-p*lambda), matching
    rung 2's marginal (fix for the F3 artefact). rung 2: seen + Poisson hidden ties at
    posterior-mean params. rung 3: params from posterior."""
    n = len(A)
    AS = np.where(O, A, 0).astype(float)
    H = ~O
    np.fill_diagonal(H, False)
    iu = np.triu_indices(n, 1)
    Hu = H[iu]
    if rung == 0:
        return AS[None]
    if rung in (1, 2):
        lam = rate_matrix(TH.mean(0), BB.mean(0), z)
    if rung == 1:
        W = AS.copy()
        W[H] = lam[H] if p is None else p * lam[H] / -np.log1p(-p)
        return W[None]
    out = np.empty((M, n, n))
    for m in range(M):
        if rung == 3:
            s = m % len(TH)
            lam = rate_matrix(TH[s], BB[s], z)
        hu = np.zeros(len(iu[0]))
        hu[Hu] = rng.poisson(lam[iu][Hu])
        W = np.zeros((n, n))
        W[iu] = hu
        out[m] = AS + W + W.T
    return out
