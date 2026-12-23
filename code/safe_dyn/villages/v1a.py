"""Model v1a (ideas/village-model-v1-math.md): hub shape a shared by all surveyed villages.
Collapsed Gibbs = v0 per-village theta/B updates (identical to vmodel.gibbs_collapsed) + a slice step on log a.
vic-v1a = per-village collapsed CAVI given a, alternated with maximising the collapsed ELBO over a (variational EM)."""
import os, sys
import numpy as np
from scipy.special import gammaln, digamma
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vmodel import village, person_friend_sample, hyper, cavi_fixed, elbo  # noqa: E402

LOGA_MU, LOGA_SD = np.log(5.0), 1.0


def surveyed_villages():
    vs = []
    for v in range(1, 78):
        try:
            village(v)
            vs.append(v)
        except Exception:
            pass
    return vs


class Village:
    """One village's survey and v0 collapsed-Gibbs state."""

    def __init__(self, v, rep, f):
        self.v = v
        A, z = village(v)
        self.A, self.z, self.n, self.K = A, z, len(A), z.max() + 1
        self.seen, self.O = person_friend_sample(A, f, np.random.default_rng([v, rep, 2026]))
        self.hp = hyper(A, self.seen, self.O)
        self.Ms = self.O.astype(float)
        AS = np.where(self.O, A, 0).astype(float)
        self.Z = np.eye(self.K)[z]
        E = self.Z.T @ AS @ self.Z
        E[np.diag_indices(self.K)] /= 2
        self.E, self.ks = E, AS.sum(1)
        self.th = np.ones(self.n)
        self.B = np.full((self.K, self.K), self.ks.mean() / max(self.n * 0.36, 1))

    def sweep(self, a, rng):
        """One v0 collapsed sweep with hub shape a (same arithmetic and RNG order as gibbs_collapsed)."""
        c, d, z, K = self.hp["c"], self.hp["d"], self.z, self.K
        th, Ms, ks = self.th, self.Ms, self.ks
        Bz = self.B[z][:, z]
        for i in range(self.n):
            rate = a + Ms[i] @ (th * Bz[i])
            th[i] = rng.gamma(a + ks[i], 1.0 / rate)
        P = Ms * np.outer(th, th)
        T = self.Z.T @ P @ self.Z
        T[np.diag_indices(K)] /= 2
        iu = np.triu_indices(K)
        Bu = rng.gamma(c + self.E[iu], 1.0 / (d + T[iu]))
        B = np.zeros((K, K))
        B[iu] = Bu
        self.B = B + B.T - np.diag(np.diag(B))


def loga_logpost(u, N, slog, ssum):
    a = np.exp(u)
    return -0.5 * ((u - LOGA_MU) / LOGA_SD) ** 2 + N * (a * np.log(a) - gammaln(a)) + (a - 1) * slog - a * ssum


def slice_step(u, f, rng, w=0.5, max_steps=50):
    """Univariate slice sampler (Neal 2003), stepping out then shrinkage."""
    y = f(u) + np.log(rng.random())
    L = u - w * rng.random()
    R = L + w
    j = int(rng.integers(max_steps))
    k = max_steps - 1 - j
    while j > 0 and f(L) > y:
        L -= w; j -= 1
    while k > 0 and f(R) > y:
        R += w; k -= 1
    while True:
        u1 = L + (R - L) * rng.random()
        if f(u1) > y:
            return u1
        if u1 < u:
            L = u1
        else:
            R = u1


def gibbs_v1a(vills, n_sweeps, burn, thin, rng, a0=5.0, keep=None):
    """Joint collapsed Gibbs over villages. keep: village ids whose theta/B samples are stored (default all).
    Returns dict(loga=(S,), th={v: (S,n)}, B={v: (S,K,K)})."""
    keep = set(keep if keep is not None else [x.v for x in vills])
    for x in vills:                       # fresh state per chain
        x.th = np.ones(x.n)
        x.B = np.full((x.K, x.K), x.ks.mean() / max(x.n * 0.36, 1))
    N = sum(x.n for x in vills)
    u = np.log(a0)
    out = dict(loga=[], th={v: [] for v in keep}, B={v: [] for v in keep})
    for it in range(n_sweeps):
        a = np.exp(u)
        for x in vills:
            x.sweep(a, rng)
        slog = sum(np.log(x.th).sum() for x in vills)
        ssum = sum(x.th.sum() for x in vills)
        u = slice_step(u, lambda t: loga_logpost(t, N, slog, ssum), rng)
        if it >= burn and (it - burn) % thin == 0:
            out["loga"].append(u)
            for x in vills:
                if x.v in keep:
                    out["th"][x.v].append(x.th.copy()); out["B"][x.v].append(x.B.copy())
    out["loga"] = np.array(out["loga"])
    out["th"] = {v: np.array(t) for v, t in out["th"].items()}
    out["B"] = {v: np.array(t) for v, t in out["B"].items()}
    return out


def vem_v1a(vills, a0=5.0, max_outer=200, tol=1e-7):
    """Variational EM for a: q(theta_v) q(B_v) by collapsed CAVI given a (to convergence), then a = argmax ELBO.
    Returns a, per-village fits, total ELBO trace (after each E-step and after each M-step)."""
    a, trace, fits = a0, [], {}
    for it in range(max_outer):
        Sl, Sm, N = 0.0, 0.0, 0
        tot = 0.0
        for x in vills:
            hp = dict(x.hp, a=a)
            fit = cavi_fixed(x.A, x.O, x.z, hp, True)
            fits[x.v] = fit
            tot += elbo(x.A, x.O, x.z, hp, True, fit["al"], fit["be"], fit["sB"], fit["rB"], fit["rho"])
            Sl += np.sum(digamma(fit["al"]) - np.log(fit["be"])); Sm += np.sum(fit["al"] / fit["be"]); N += x.n
        trace.append(tot)
        g = lambda u: -(N * (np.exp(u) * u - gammaln(np.exp(u))) + (np.exp(u) - 1) * Sl - np.exp(u) * Sm)
        u = minimize_scalar(g, bounds=(np.log(0.05), np.log(500)), method="bounded", options=dict(xatol=1e-10)).x
        # ELBO after the M-step changes only by the a-terms
        trace.append(tot + (-g(u)) - (-g(np.log(a))))
        a_new = float(np.exp(u))
        if abs(a_new - a) / a < tol:
            a = a_new
            break
        a = a_new
    for x in vills:                        # final E-step at the final a
        fits[x.v] = cavi_fixed(x.A, x.O, x.z, dict(x.hp, a=a), True)
    return dict(a=a, fits=fits, elbo=trace, outer_iters=it + 1)


BETA_SD = 0.5


def gibbs_attr(A, O, z, hp, X, n_iter, burn, thin, rng, beta_fixed=None):
    """Fast-loop idea B: v0 collapsed Gibbs with theta_i ~ Gamma(a, a exp(-beta . x_i)) (X centred), beta ~ N(0, 0.5^2)
    per coefficient, one slice step per coordinate per sweep. beta_fixed: B' (beta held at given values).
    Returns TH (S, n), BB (S, K, K), BETA (S, p)."""
    n, K = len(A), z.max() + 1
    Ms = O.astype(float)
    AS = np.where(O, A, 0).astype(float)
    Z = np.eye(K)[z]
    E = Z.T @ AS @ Z
    E[np.diag_indices(K)] /= 2
    ks = AS.sum(1)
    a, c, d = hp["a"], hp["c"], hp["d"]
    th = np.ones(n)
    B = np.full((K, K), ks.mean() / max(n * 0.36, 1))
    beta = np.zeros(X.shape[1]) if beta_fixed is None else np.asarray(beta_fixed, float)
    TH, BB, BE = [], [], []
    iu = np.triu_indices(K)
    for it in range(n_iter):
        Bz = B[z][:, z]
        prate = a * np.exp(-X @ beta)
        for i in range(n):
            th[i] = rng.gamma(a + ks[i], 1.0 / (prate[i] + Ms[i] @ (th * Bz[i])))
        P = Ms * np.outer(th, th)
        T = Z.T @ P @ Z
        T[np.diag_indices(K)] /= 2
        Bu = rng.gamma(c + E[iu], 1.0 / (d + T[iu]))
        B = np.zeros((K, K)); B[iu] = Bu
        B = B + B.T - np.diag(np.diag(B))
        if beta_fixed is None:
            for j in range(len(beta)):
                def lp(bj, j=j):
                    b = beta.copy(); b[j] = bj
                    eta = X @ b
                    return float(-a * np.sum(eta) - a * np.sum(th * np.exp(-eta)) - 0.5 * (bj / BETA_SD) ** 2)
                beta[j] = slice_step(beta[j], lp, rng, w=0.3)
        if it >= burn and (it - burn) % thin == 0:
            TH.append(th.copy()); BB.append(B.copy()); BE.append(beta.copy())
    return np.array(TH), np.array(BB), np.array(BE)


def gibbs_closure(A, O, z, hp, F, n_iter, burn, thin, rng, u_sd=1.0):
    """Fast-loop idea E: v0 collapsed Gibbs with lambda_ij = theta_i theta_j B_zz * exp(sum_k u_k F_k,ij), F (q, n, n)
    symmetric features built from seen ties (co-naming counts). u_k = log g_k ~ N(0, u_sd^2), slice step each.
    theta, B stay conjugate. Returns TH (S, n), BB (S, K, K), U (S, q)."""
    n, K = len(A), z.max() + 1
    Ms = O.astype(float)
    AS = np.where(O, A, 0).astype(float)
    Z = np.eye(K)[z]
    E = Z.T @ AS @ Z
    E[np.diag_indices(K)] /= 2
    ks = AS.sum(1)
    a, c, d = hp["a"], hp["c"], hp["d"]
    q = len(F)
    SF = np.array([0.5 * np.sum(AS * F[k]) for k in range(q)])      # sum over seen ties (unordered) of F_k
    th = np.ones(n)
    B = np.full((K, K), ks.mean() / max(n * 0.36, 1))
    u = np.zeros(q)
    iu = np.triu_indices(K)
    TH, BB, UU = [], [], []
    for it in range(n_iter):
        W = np.exp(np.tensordot(u, F, 1)) * Ms
        Bz = B[z][:, z]
        for i in range(n):
            th[i] = rng.gamma(a + ks[i], 1.0 / (a + (W[i] * Bz[i]) @ th))
        P = W * np.outer(th, th)
        T = Z.T @ P @ Z
        T[np.diag_indices(K)] /= 2
        Bu = rng.gamma(c + E[iu], 1.0 / (d + T[iu]))
        B = np.zeros((K, K)); B[iu] = Bu
        B = B + B.T - np.diag(np.diag(B))
        base = Ms * np.outer(th, th) * B[z][:, z]
        for k in range(q):
            rest = np.exp(np.tensordot(np.delete(u, k), np.delete(F, k, 0), 1)) * base if q > 1 else base
            def lp(uk, k=k, rest=rest):
                return float(uk * SF[k] - 0.5 * np.sum(rest * np.exp(uk * F[k])) - 0.5 * (uk / u_sd) ** 2)
            u[k] = slice_step(u[k], lp, rng, w=0.3)
        if it >= burn and (it - burn) % thin == 0:
            TH.append(th.copy()); BB.append(B.copy()); UU.append(u.copy())
    return np.array(TH), np.array(BB), np.array(UU)


def gibbs_attr_closure(A, O, z, hp, X, F, n_iter, burn, thin, rng, u_sd=1.0, beta_fixed=None, u_fixed=None):
    """Round-3 arm B2E: attributes in popularity (as gibbs_attr) and co-naming closure (as gibbs_closure) jointly.
    lambda_ij = theta_i theta_j B_zz exp(sum_k u_k F_k,ij); theta_i ~ Gamma(a, a exp(-beta . x_i)); beta ~ N(0, 0.5^2);
    u_k ~ N(0, u_sd^2). beta_fixed / u_fixed hold that block at given values (nesting tests).
    Returns TH (S, n), BB (S, K, K), BETA (S, p), U (S, q)."""
    n, K = len(A), z.max() + 1
    Ms = O.astype(float)
    AS = np.where(O, A, 0).astype(float)
    Z = np.eye(K)[z]
    E = Z.T @ AS @ Z
    E[np.diag_indices(K)] /= 2
    ks = AS.sum(1)
    a, c, d = hp["a"], hp["c"], hp["d"]
    q = len(F)
    SF = np.array([0.5 * np.sum(AS * F[k]) for k in range(q)])
    th = np.ones(n)
    B = np.full((K, K), ks.mean() / max(n * 0.36, 1))
    beta = np.zeros(X.shape[1]) if beta_fixed is None else np.asarray(beta_fixed, float)
    u = np.zeros(q) if u_fixed is None else np.asarray(u_fixed, float)
    iu = np.triu_indices(K)
    TH, BB, BE, UU = [], [], [], []
    for it in range(n_iter):
        W = np.exp(np.tensordot(u, F, 1)) * Ms
        Bz = B[z][:, z]
        prate = a * np.exp(-X @ beta)
        for i in range(n):
            th[i] = rng.gamma(a + ks[i], 1.0 / (prate[i] + (W[i] * Bz[i]) @ th))
        P = W * np.outer(th, th)
        T = Z.T @ P @ Z
        T[np.diag_indices(K)] /= 2
        Bu = rng.gamma(c + E[iu], 1.0 / (d + T[iu]))
        B = np.zeros((K, K)); B[iu] = Bu
        B = B + B.T - np.diag(np.diag(B))
        for j in (range(len(beta)) if beta_fixed is None else []):
            def lpb(bj, j=j):
                b = beta.copy(); b[j] = bj
                eta = X @ b
                return float(-a * np.sum(eta) - a * np.sum(th * np.exp(-eta)) - 0.5 * (bj / BETA_SD) ** 2)
            beta[j] = slice_step(beta[j], lpb, rng, w=0.3)
        base = Ms * np.outer(th, th) * B[z][:, z]
        for k in (range(q) if u_fixed is None else []):
            rest = np.exp(np.tensordot(np.delete(u, k), np.delete(F, k, 0), 1)) * base if q > 1 else base
            def lpu(uk, k=k, rest=rest):
                return float(uk * SF[k] - 0.5 * np.sum(rest * np.exp(uk * F[k])) - 0.5 * (uk / u_sd) ** 2)
            u[k] = slice_step(u[k], lpu, rng, w=0.3)
        if it >= burn and (it - burn) % thin == 0:
            TH.append(th.copy()); BB.append(B.copy()); BE.append(beta.copy()); UU.append(u.copy())
    return np.array(TH), np.array(BB), np.array(BE), np.array(UU)
