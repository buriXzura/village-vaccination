"""P4 core: degree-corrected SBM with a probit opinion layer, and Friedkin-Johnsen cost.

Model (undirected, i < j):
    z_i ~ Cat(pi)
    theta_i ~ Gamma(a_theta, b_theta)
    B_kl ~ Gamma(a_B, b_B)
    A_ij ~ Poisson(theta_i theta_j B_{z_i z_j})
    s_i ~ N(mu_{z_i}, 1),  y_i = 1{s_i > 0}

The scale split between theta and B is not identified; only the rates
lambda_ij = theta_i theta_j B_{z_i z_j} are, and every decision quantity depends
on the rates alone.

FJ with k stubborn mediators: (I + L + D_M) x = s + W c, where W[i, a] = omega
if mediator a attaches to person i. Cost = polarisation + disagreement
= sum_i (x_i - mean x)^2 + sum_{i<j} A_ij (x_i - x_j)^2 = x^T Q x with
Q = I - 11^T/n + L.
"""
import numpy as np


def simulate(n, pi, B, mu, theta_shape, rng):
    """Draw a network and opinions from the model. B is the K x K rate matrix."""
    K = len(pi)
    z = rng.choice(K, size=n, p=pi)
    theta = rng.gamma(theta_shape, 1.0 / theta_shape, size=n)  # mean 1
    lam = np.outer(theta, theta) * B[np.ix_(z, z)]
    upper = np.triu(rng.poisson(lam), 1)
    A = upper + upper.T
    s = mu[z] + rng.standard_normal(n)
    y = (s > 0).astype(int)
    return dict(z=z, theta=theta, A=A, s=s, y=y)


def sbm_rates(n, c_in, c_out):
    """Two equal blocks with mean within/between degree c_in, c_out (theta mean 1)."""
    return np.array([[c_in, c_out], [c_out, c_in]]) * 2.0 / n


def observe(n, frac_dyads, frac_labels, rng):
    """Known random masks: which dyads (links and non-links) and which labels we see."""
    upper = np.triu(rng.random((n, n)) < frac_dyads, 1)
    O = upper | upper.T
    lab = rng.random(n) < frac_labels
    return O, lab


def laplacian(A):
    return np.diag(A.sum(1)) - A


def cost_matrix(A):
    n = A.shape[0]
    return np.eye(n) - np.ones((n, n)) / n + laplacian(A)


def fj_equilibrium(A, s, attach=(), stances=(), omega=1.0):
    """Equilibrium human opinions with mediators; attach is a list of index arrays."""
    n = len(s)
    W = np.zeros((n, len(attach)))
    for a, S in enumerate(attach):
        W[np.asarray(S, int), a] = omega
    M = np.eye(n) + laplacian(A) + np.diag(W.sum(1))
    return np.linalg.solve(M, s + W @ np.asarray(stances, float))


def fj_cost(A, s, attach=(), stances=(), omega=1.0):
    x = fj_equilibrium(A, s, attach, stances, omega)
    return float(x @ cost_matrix(A) @ x)


def musco_cost(A, s):
    """No-mediator closed form (Musco et al. 2018): s_bar^T (I + L)^{-1} s_bar."""
    sb = s - s.mean()
    return float(sb @ np.linalg.solve(np.eye(len(s)) + laplacian(A), sb))
