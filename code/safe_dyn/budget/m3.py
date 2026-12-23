"""Model M3 (spec-budget-M3-2026-12-01.md) and its three fits on one replicate's surveys (68 villages, C-rand 20%).
  log lam_ij = alpha_v + sum_s beta_s (z_is + z_js) + B[c_i, c_j],  A_ij ~ Bernoulli(1 - exp(-lam_ij))
  z: leader, educ_mid, educ_high, rooms_2, rooms_3p (features.py); c: OBC (ref), SC, ST, General, other; B symmetric, B[OBC,OBC] = 0.
  beta_s, free B ~ N(0, 1); alpha_v ~ N(mu, 1); mu ~ N(0, 1).  No log(n-1) offset, no theta.
Seen pairs are aggregated per village by type (z_i + z_j, caste pair): counts N and ties Y.
Fits: MAP (L-BFGS on the joint log posterior), VI (mean-field Gaussian, NumPyro AutoNormal, reparameterised ELBO),
NUTS (4 chains). Parameter vector order: alpha (V), mu, beta (5), Bfree (14)."""
import os, sys
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "villages"))
from vmodel import village  # noqa: E402
from fastloop import random_sample  # noqa: E402
from features import features  # noqa: E402
from run3 import all_villages  # noqa: E402

G = 5
PAIRS = [(a, b) for a in range(G) for b in range(a, G)]
PID = {p: k for k, p in enumerate(PAIRS)}
FREE = [k for k, p in enumerate(PAIRS) if p != (0, 0)]          # 14 free B entries
ZCOLS = [0, 2, 3, 4, 5]                                         # leader, educ_mid, educ_high, rooms_2, rooms_3p


class VSurvey:
    def __init__(self, v, rep):
        self.v = v
        A, _ = village(v)
        F, cg = features(v)
        self.A, self.n, self.Z, self.c = A, len(A), F[:, ZCOLS], np.asarray(cg, int)
        self.seen, self.O = random_sample(A, 0.2, np.random.default_rng([v, rep, 2027]))
        iu = np.triu_indices(self.n, 1)
        self.iu = iu
        self.Xp = self.Z[iu[0]] + self.Z[iu[1]]
        self.cp = np.array([PID[(min(a, b), max(a, b))] for a, b in zip(self.c[iu[0]], self.c[iu[1]])])
        self.sp = self.O[iu]
        key = np.column_stack([self.Xp, self.cp])
        u, inv = np.unique(key[self.sp], axis=0, return_inverse=True)
        a = A[iu][self.sp].astype(float)
        self.TX, self.Tc = u[:, :5].astype(float), u[:, 5].astype(int)
        self.TN = np.bincount(inv.ravel(), minlength=len(u)).astype(float)
        self.TY = np.bincount(inv.ravel(), a, minlength=len(u)).astype(float)
        AS = np.where(self.O, A, 0)
        self.AS = AS

    def eta_pairs(self, alpha, beta, Bfull):
        return alpha + self.Xp @ beta + Bfull[self.cp]


def build(rep, vs=None):
    vs = vs or all_villages()
    return [VSurvey(v, rep) for v in vs]


def stacked(svs):
    vi = np.concatenate([np.full(len(s.TN), j) for j, s in enumerate(svs)])
    return vi, np.vstack([s.TX for s in svs]), np.concatenate([s.Tc for s in svs]), np.concatenate([s.TN for s in svs]), np.concatenate([s.TY for s in svs])


def Bfull(bfree):
    B = np.zeros(len(PAIRS))
    B[FREE] = bfree
    return B


def _jax():
    import jax
    jax.config.update("jax_enable_x64", True)
    return jax


def model_fn(svs):
    import jax.numpy as jnp
    import numpyro, numpyro.distributions as dist
    vi, TX, Tc, TN, TY = stacked(svs)
    V = len(svs)
    free = jnp.array(FREE)

    def model():
        mu = numpyro.sample("mu", dist.Normal(0.0, 1.0))
        alpha = numpyro.sample("alpha", dist.Normal(mu, 1.0).expand([V]).to_event(1))
        beta = numpyro.sample("beta", dist.Normal(0.0, 1.0).expand([5]).to_event(1))
        bf = numpyro.sample("Bfree", dist.Normal(0.0, 1.0).expand([len(FREE)]).to_event(1))
        B = jnp.zeros(len(PAIRS)).at[free].set(bf)
        lam = jnp.exp(alpha[vi] + TX @ beta + B[Tc])
        numpyro.factor("lik", jnp.sum(TY * jnp.log(-jnp.expm1(-lam)) - (TN - TY) * lam))
    return model


def fit_map(svs, x0=None):
    jax = _jax()
    import jax.numpy as jnp
    from numpyro.infer.util import log_density
    from scipy.optimize import minimize
    model = model_fn(svs)
    V = len(svs)

    def unpack(w):
        return dict(alpha=w[:V], mu=w[V], beta=w[V + 1:V + 6], Bfree=w[V + 6:])

    f = jax.jit(jax.value_and_grad(lambda w: -log_density(model, (), {}, unpack(w))[0]))
    w0 = np.r_[np.full(V, -2.3), -2.3, np.zeros(5), np.zeros(len(FREE))] if x0 is None else x0
    r = minimize(lambda w: tuple(np.asarray(t, float) for t in f(jnp.asarray(w))), w0, jac=True, method="L-BFGS-B", options=dict(maxiter=5000))
    return {k: np.asarray(v) for k, v in unpack(r.x).items()}, dict(success=bool(r.success), nit=int(r.nit), fun=float(r.fun))


def fit_vi(svs, seed=0, steps=20000, lr=0.01):
    jax = _jax()
    import numpyro
    from numpyro.infer import SVI, Trace_ELBO
    from numpyro.infer.autoguide import AutoNormal
    model = model_fn(svs)
    guide = AutoNormal(model, init_scale=0.05)
    svi = SVI(model, guide, numpyro.optim.Adam(lr), Trace_ELBO())
    res = svi.run(jax.random.PRNGKey(seed), steps, progress_bar=False)
    q = guide.quantiles(res.params, [0.5])
    loc = {k: np.asarray(v) for k, v in guide.median(res.params).items()}
    scale = {k.replace("_auto_scale", ""): np.asarray(v) for k, v in res.params.items() if k.endswith("_auto_scale")}
    loss = np.asarray(res.losses)
    return loc, scale, dict(final_elbo=float(-loss[-1000:].mean()), elbo_change_last_half=float(loss[steps // 2:steps // 2 + 1000].mean() - loss[-1000:].mean()))


def vi_draws(loc, scale, n, rng):
    return {k: loc[k] + scale[k] * rng.normal(size=(n,) + np.shape(loc[k])) for k in loc}


def fit_nuts(svs, seed=0, warmup=1000, samples=1000, chains=4):
    jax = _jax()
    import numpyro
    numpyro.set_host_device_count(4)
    from numpyro.infer import MCMC, NUTS
    mc = MCMC(NUTS(model_fn(svs), target_accept_prob=0.9), num_warmup=warmup, num_samples=samples, num_chains=chains,
              chain_method="parallel", progress_bar=False)
    mc.run(jax.random.PRNGKey(seed))
    s = {k: np.asarray(v) for k, v in mc.get_samples(group_by_chain=True).items()}
    return s, int(np.sum(mc.get_extra_fields()["diverging"]))
