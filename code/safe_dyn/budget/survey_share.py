"""Survey share x pooling (ideas/spec-survey-share-2026-12-03.md).  R = 1.0, loss (a) ('mean' greedy), budgets 5/10/15%.
python survey_share.py fit <rep> [villages...]   pooled (5-40%), cold-start folds (0%), alone fits -> results/survey_share/fits_rep<rep>.npz/.json
python survey_share.py job <v> <rep>             one planner job (prints only timing)
python survey_share.py pilot                     3 villages, rep 0 -> pilot.jsonl (gate + timing only)
python survey_share.py jobs [workers]            68 villages x reps -> jobs.jsonl"""
import os, sys, json, time
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "cascade"))
from m3 import VSurvey, PID, FREE, PAIRS, ZCOLS, fit_map, fit_nuts, Bfull, _jax  # noqa: E402
from run_budget import worlds, draws, M, NPLAN, NPLAN_OR, NSCORE, BUDGETS  # noqa: E402
from common import live_edges, cascade_sizes, greedy  # noqa: E402
from vmodel import village, kappa  # noqa: E402
from features import features  # noqa: E402
from run3 import all_villages  # noqa: E402

OUT = os.path.join(HERE, "results", "survey_share")
SHARES = [0.0, 0.05, 0.10, 0.20, 0.40]
SPOS = [0.05, 0.10, 0.20, 0.40]
R = 1.0
NDRAW = 20
PILOT_V = None  # set in main: smallest, median, largest


class SSurvey(VSurvey):
    """M3 survey object with a nested survey: the first ceil(s n) households of one permutation [v, rep, 2031]."""
    def __init__(self, v, rep, share, seen=None):
        """seen: optional list of interviewee indices, used in place of the permutation prefix (adaptive.py)."""
        self.v, self.share = v, share
        A, _ = village(v)
        F, cg = features(v)
        self.A, self.n, self.Z, self.c = A, len(A), F[:, ZCOLS], np.asarray(cg, int)
        self.seen = np.zeros(self.n, bool)
        if seen is None:
            perm = np.random.default_rng([v, rep, 2031]).permutation(self.n)
            self.seen[perm[:int(np.ceil(share * self.n - 1e-9))]] = True
        else:
            self.seen[list(seen)] = True
        self.O = self.seen[:, None] | self.seen[None, :]
        np.fill_diagonal(self.O, False)
        iu = np.triu_indices(self.n, 1)
        self.iu = iu
        self.Xp = self.Z[iu[0]] + self.Z[iu[1]]
        self.cp = np.array([PID[(min(a, b), max(a, b))] for a, b in zip(self.c[iu[0]], self.c[iu[1]])])
        self.sp = self.O[iu]
        key = np.column_stack([self.Xp, self.cp])
        if self.sp.any():
            u, inv = np.unique(key[self.sp], axis=0, return_inverse=True)
            a = A[iu][self.sp].astype(float)
            self.TX, self.Tc = u[:, :5].astype(float), u[:, 5].astype(int)
            self.TN = np.bincount(inv.ravel(), minlength=len(u)).astype(float)
            self.TY = np.bincount(inv.ravel(), a, minlength=len(u)).astype(float)
        else:
            self.TX, self.Tc, self.TN, self.TY = np.zeros((0, 5)), np.zeros(0, int), np.zeros(0), np.zeros(0)
        self.AS = np.where(self.O, A, 0)


def folds(vs):
    """4 size-balanced folds of 17 (seed tag 2032): villages sorted by n, each block of 4 assigned by a random permutation."""
    rng = np.random.default_rng(2032)
    order = sorted(vs, key=lambda v: (len(village(v)[0]), v))
    f = {}
    for b in range(0, len(order), 4):
        for k, v in zip(rng.permutation(4), order[b:b + 4]):
            f[v] = int(k)
    return f


# ---------------- alone fits (one village; alpha ~ N(0, sqrt 2)) ----------------
def alone_model():
    import jax.numpy as jnp
    import numpyro, numpyro.distributions as dist
    free = jnp.array(FREE)

    def model(TX, Tc, TN, TY):
        alpha = numpyro.sample("alpha", dist.Normal(0.0, np.sqrt(2.0)))
        beta = numpyro.sample("beta", dist.Normal(0.0, 1.0).expand([5]).to_event(1))
        bf = numpyro.sample("Bfree", dist.Normal(0.0, 1.0).expand([len(FREE)]).to_event(1))
        B = jnp.zeros(len(PAIRS)).at[free].set(bf)
        lam = jnp.exp(alpha + TX @ beta + B[Tc])
        numpyro.factor("lik", jnp.sum(TY * jnp.log(-jnp.expm1(-lam)) - (TN - TY) * lam))
    return model


def pad(s, L):
    k = len(s.TN)
    assert k <= L, (k, L)
    TX = np.zeros((L, 5)); TX[:k] = s.TX
    Tc = np.zeros(L, int); Tc[:k] = s.Tc
    TN = np.zeros(L); TN[:k] = s.TN
    TY = np.zeros(L); TY[:k] = s.TY
    return TX, Tc, TN, TY


class AloneFitter:
    def __init__(self, L):
        jax = _jax()
        import jax.numpy as jnp
        import numpyro
        numpyro.set_host_device_count(4)
        from numpyro.infer import MCMC, NUTS
        from numpyro.infer.util import log_density
        self.L, self.jax, self.jnp = L, jax, jnp
        model = alone_model()
        self.mc = MCMC(NUTS(model, target_accept_prob=0.9), num_warmup=1000, num_samples=1000, num_chains=4,
                       chain_method="parallel", progress_bar=False, jit_model_args=True)

        def unpack(w):
            return dict(alpha=w[0], beta=w[1:6], Bfree=w[6:])
        self.unpack = unpack
        self.f = jax.jit(jax.value_and_grad(lambda w, a, b, c, d: -log_density(model, (a, b, c, d), {}, unpack(w))[0]))

    def map(self, data):
        from scipy.optimize import minimize
        jd = [self.jnp.asarray(x) for x in data]
        w0 = np.r_[-2.3, np.zeros(5), np.zeros(len(FREE))]
        r = minimize(lambda w: tuple(np.asarray(t, float) for t in self.f(self.jnp.asarray(w), *jd)), w0, jac=True,
                     method="L-BFGS-B", options=dict(maxiter=5000))
        return {k: np.asarray(v) for k, v in self.unpack(r.x).items()}, bool(r.success)

    def nuts(self, data, seed):
        from numpyro.diagnostics import split_gelman_rubin
        self.mc.run(self.jax.random.PRNGKey(seed), *[self.jnp.asarray(x) for x in data])
        s = {k: np.asarray(v) for k, v in self.mc.get_samples(group_by_chain=True).items()}
        div = int(np.sum(self.mc.get_extra_fields()["diverging"]))
        rhat = max(float(np.max(split_gelman_rubin(s[k]))) for k in s)
        return s, div, rhat


def thin(ns):
    flat = {k: v.reshape(-1, *v.shape[2:]) for k, v in ns.items()}
    idx = np.linspace(0, len(flat["beta"]) - 1, M).astype(int)
    return flat, {k: v[idx] for k, v in flat.items()}


def run_fit(rep, only=None):
    from numpyro.diagnostics import split_gelman_rubin
    os.makedirs(OUT, exist_ok=True)
    vs = all_villages()
    save, js = dict(villages=np.array(vs)), dict(rep=rep, pooled={}, cold={}, alone={}, seconds={})
    S = {s: [SSurvey(v, rep, s) for v in vs] for s in SPOS}
    # pooled fits, 5-40%
    t0 = time.time()
    for s in SPOS:
        mp, minfo = fit_map(S[s])
        ns, div = fit_nuts(S[s], seed=rep)
        flat, th = thin(ns)
        tag = f"p{int(100 * s)}"
        for k, v in mp.items():
            save[f"{tag}_map_{k}"] = v
        for k, v in th.items():
            save[f"{tag}_nuts_{k}"] = v
        save[f"{tag}_nuts_alpha_sd"] = flat["alpha"].std(0)
        js["pooled"][tag] = dict(map=minfo, divergences=div, rhat_max=max(float(np.max(split_gelman_rubin(ns[k]))) for k in ns),
                                 map_mu=float(mp["mu"]), map_beta=mp["beta"].tolist(), map_Bfree=mp["Bfree"].tolist(),
                                 nuts_mu=(float(flat["mu"].mean()), float(flat["mu"].std())))
        print(tag, js["pooled"][tag]["divergences"], js["pooled"][tag]["rhat_max"], flush=True)
    js["seconds"]["pooled"] = time.time() - t0
    # cold start, 0%: 4 folds, fit on the other 51 villages' 20% surveys; held-out villages contribute no rows
    t0 = time.time()
    F = folds(vs)
    S0 = [SSurvey(v, rep, 0.0) for v in vs]
    for k in range(4):
        svs = [S0[j] if F[v] == k else S[0.20][j] for j, v in enumerate(vs)]
        mp, minfo = fit_map(svs)
        ns, div = fit_nuts(svs, seed=100 + 10 * rep + k)
        flat, th = thin(ns)
        for kk, v in mp.items():
            save[f"c{k}_map_{kk}"] = v
        for kk, v in th.items():
            save[f"c{k}_nuts_{kk}"] = v
        save[f"c{k}_nuts_alpha_sd"] = flat["alpha"].std(0)
        js["cold"][k] = dict(heldout=[v for v in vs if F[v] == k], map=minfo, divergences=div,
                             rhat_max=max(float(np.max(split_gelman_rubin(ns[kk]))) for kk in ns),
                             map_mu=float(mp["mu"]), nuts_mu=(float(flat["mu"].mean()), float(flat["mu"].std())),
                             map_beta=mp["beta"].tolist(), map_Bfree=mp["Bfree"].tolist())
        print("cold", k, div, js["cold"][k]["rhat_max"], flush=True)
    js["seconds"]["cold"] = time.time() - t0
    save["fold"] = np.array([F[v] for v in vs])
    # alone fits, 5-40%
    t0 = time.time()
    L = max(len(s.TN) for ss in S.values() for s in ss)
    af = AloneFitter(L)
    av = vs if only is None else only
    for s in SPOS:
        tag = f"a{int(100 * s)}"
        A = dict(map_alpha=np.full(len(vs), np.nan), map_beta=np.full((len(vs), 5), np.nan), map_Bfree=np.full((len(vs), 14), np.nan),
                 nuts_alpha=np.full((len(vs), M), np.nan), nuts_beta=np.full((len(vs), M, 5), np.nan),
                 nuts_Bfree=np.full((len(vs), M, 14), np.nan), nuts_alpha_sd=np.full(len(vs), np.nan))
        info = {}
        for j, v in enumerate(vs):
            if v not in av:
                continue
            data = pad(S[s][j], L)
            mp, ok = af.map(data)
            ns, div, rhat = af.nuts(data, seed=1000 * rep + j)
            flat, th = thin(ns)
            A["map_alpha"][j], A["map_beta"][j], A["map_Bfree"][j] = mp["alpha"], mp["beta"], mp["Bfree"]
            A["nuts_alpha"][j], A["nuts_beta"][j], A["nuts_Bfree"][j] = th["alpha"], th["beta"], th["Bfree"]
            A["nuts_alpha_sd"][j] = flat["alpha"].std()
            info[int(v)] = dict(map_ok=ok, div=div, rhat=rhat, n_seen=int(S[s][j].seen.sum()), n_types=len(S[s][j].TN),
                                corner=bool(max(np.abs(mp["beta"]).max(), np.abs(mp["Bfree"]).max()) > 3))
        for k, v in A.items():
            save[f"{tag}_{k}"] = v
        js["alone"][tag] = info
        print(tag, "done", time.time() - t0, flush=True)
    js["seconds"]["alone"] = time.time() - t0
    np.savez_compressed(os.path.join(OUT, f"fits_rep{rep}.npz"), **save)
    json.dump(js, open(os.path.join(OUT, f"fits_rep{rep}.json"), "w"), indent=1)
    print(json.dumps(js["seconds"]))


# ---------------- planner jobs ----------------
def pars_for(z, tag, kind, j):
    """M (alpha_v, beta, Bfull) from a saved fit. tag: p5..p40, c0..c3, a5..a40; kind: map / nuts."""
    if kind == "map":
        a = z[f"{tag}_map_alpha"]
        al = float(a[j]) if a.ndim else float(a)
        if tag.startswith("a"):
            return [(al, z[f"{tag}_map_beta"][j], Bfull(z[f"{tag}_map_Bfree"][j]))] * M
        return [(al, z[f"{tag}_map_beta"], Bfull(z[f"{tag}_map_Bfree"]))] * M
    if tag.startswith("a"):
        return [(float(z[f"{tag}_nuts_alpha"][j, m]), z[f"{tag}_nuts_beta"][j, m], Bfull(z[f"{tag}_nuts_Bfree"][j, m])) for m in range(M)]
    return [(float(z[f"{tag}_nuts_alpha"][m, j]), z[f"{tag}_nuts_beta"][m], Bfull(z[f"{tag}_nuts_Bfree"][m])) for m in range(M)]


def acq_survey(A, seen, kmax, rng):
    """Acquaintance immunisation from the survey only. Returns order and the number of fallback (uniform) picks."""
    n = len(A)
    ints = np.flatnonzero(seen)
    dosed, order, fb = np.zeros(n, bool), [], 0
    nb = [np.flatnonzero(A[i]) for i in ints]
    while len(order) < kmax:
        avail = [k for k, x in enumerate(nb) if (~dosed[x]).any()]
        if not avail:                       # every interviewee's row is dosed: fall back to a uniform undosed household
            c = int(rng.choice(np.flatnonzero(~dosed))); fb += 1
        else:
            k = int(rng.integers(len(ints)))
            x = nb[k][~dosed[nb[k]]]
            if len(x) == 0:
                continue
            c = int(rng.choice(x))
        dosed[c] = True; order.append(c)
    return order, fb


def acq_ask(A, kmax, rng):
    n = len(A)
    dosed, order, asked = np.zeros(n, bool), [], 0
    nb = [np.flatnonzero(A[i]) for i in range(n)]
    while len(order) < kmax:
        i = int(rng.integers(n)); asked += 1
        if len(nb[i]) == 0:
            continue
        c = int(rng.choice(nb[i]))
        if not dosed[c]:
            dosed[c] = True; order.append(c)
        if asked > 1000 * n:
            raise RuntimeError("acq-ask stuck")
    return order, asked


def job(args):
    v, rep = args[:2]
    pilot = len(args) > 2 and args[2]
    t0 = time.time()
    z = np.load(os.path.join(OUT, f"fits_rep{rep}.npz"))
    vs = list(z["villages"])
    j = vs.index(v)
    fold = int(z["fold"][j])
    A, _ = village(v)
    n = len(A)
    D = A.sum(1)
    p = R / (kappa(A) - 1)
    ns = max(2, int(round(0.03 * n)))
    kmax = int(np.ceil(0.15 * n))
    ncand = max(40, 2 * kmax)
    thr = 0.25 * n
    Ks = [int(np.ceil(b * n)) for b in BUDGETS]
    Up, Sp = draws(n, NPLAN, ns, np.random.default_rng([v, rep, int(10 * R), 1]))
    Us, Ss = draws(n, NSCORE, ns, np.random.default_rng([v, rep, int(10 * R), 2]))
    LEt = live_edges(A[None].astype(float), Us, p)
    sc = lambda S: (lambda x: dict(mean=float(x.mean()), bad=float(np.mean(x > thr))))(cascade_sizes(LEt, Ss, n, S))
    scores = lambda order: {str(K): sc(order[:K]) for K in Ks}
    res = dict(v=v, rep=rep, R=R, n=n, p=p, n_seeds=ns, kmax=kmax, Ks=Ks, fold=fold, empty=sc([]), arms={}, sec={})
    # oracle (same seeds as budget-M3, so its 'mean' plan should match budget-M3's)
    t = time.time()
    Uo, So = draws(n, NPLAN_OR, ns, np.random.default_rng([v, rep, int(10 * R), 3]))
    o = [int(i) for i in greedy(live_edges(A[None].astype(float), Uo, p), So, n, [int(i) for i in np.argsort(-A.sum(1))[:ncand]], kmax, thr, "mean")[-1]]
    res["arms"]["oracle"] = dict(order=o, scores=scores(o)); res["sec"]["oracle"] = time.time() - t
    # share-independent random arms
    t = time.time()
    rnd = [[int(i) for i in np.random.default_rng([v, rep, 2034, d]).permutation(n)[:kmax]] for d in range(NDRAW)]
    aa = [acq_ask(A, kmax, np.random.default_rng([v, rep, 2035, d])) for d in range(NDRAW)]
    res["arms"]["random"] = dict(orders=rnd, scores=[scores(x) for x in rnd])
    res["arms"]["acq-ask"] = dict(orders=[x[0] for x in aa], asked=[x[1] for x in aa], scores=[scores(x[0]) for x in aa])
    res["sec"]["random+acq-ask"] = time.time() - t
    res["acq_ask_deg"] = dict(picks=float(np.mean([D[x[0][:Ks[1]]].mean() for x in aa])), village=float(D.mean()))
    for si, s in enumerate(SHARES):
        S = SSurvey(v, rep, s)
        st = f"{int(100 * s)}"
        cell = res["arms"].setdefault(st, {})
        res.setdefault("seen", {})[st] = [int(i) for i in np.flatnonzero(S.seen)]
        model_arms = [("NUTS-pooled", f"c{fold}" if s == 0 else f"p{st}", "nuts"), ("MAP-pooled", f"c{fold}" if s == 0 else f"p{st}", "map")]
        if s > 0:
            model_arms += [("NUTS-alone", f"a{st}", "nuts"), ("MAP-alone", f"a{st}", "map")]
        for ai, (arm, tag, kind) in enumerate(model_arms):
            t = time.time()
            pars = pars_for(z, tag, kind, j)
            W, Ek = worlds(S, pars, np.random.default_rng([v, rep, 13, si]))
            cands = [int(i) for i in np.argsort(-Ek)[:ncand]]
            order = [int(i) for i in greedy(live_edges(W, Up, p), Sp, n, cands, kmax, thr, "mean")[-1]]
            cell[arm] = dict(order=order, scores=scores(order)); res["sec"][f"{arm}@{st}"] = time.time() - t
        if s > 0:
            t = time.time()
            obs = S.AS.sum(1)
            order = [int(i) for i in greedy(live_edges(S.AS[None].astype(float), Up, p), Sp, n,
                                            [int(i) for i in np.argsort(-obs)[:ncand]], kmax, thr, "mean")[-1]]
            cell["observed"] = dict(order=order, scores=scores(order)); res["sec"][f"observed@{st}"] = time.time() - t
            bl = [int(i) for i in np.argsort(-obs, kind="stable")[:kmax]]
            cell["blind"] = dict(order=bl, scores=scores(bl))
            t = time.time()
            acs = [acq_survey(A, S.seen, kmax, np.random.default_rng([v, rep, 2033, si, d])) for d in range(NDRAW)]
            cell["acq-survey"] = dict(orders=[x[0] for x in acs], fallback=[x[1] for x in acs], scores=[scores(x[0]) for x in acs])
            res["sec"][f"acq-survey@{st}"] = time.time() - t
    res["t"] = time.time() - t0
    print(f"v{v} rep{rep} n{n} {res['t']:.0f}s", flush=True)
    return res


def pilot_villages():
    vs = sorted(all_villages(), key=lambda v: len(village(v)[0]))
    return [vs[0], vs[len(vs) // 2], vs[-1]]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    c = sys.argv[1]
    if c == "fit":
        run_fit(int(sys.argv[2]), [int(x) for x in sys.argv[3:]] or None)
    elif c == "job":
        r = job((int(sys.argv[2]), int(sys.argv[3])))
        print(json.dumps(r["sec"]))
    elif c in ("pilot", "jobs"):
        pp = os.path.join(OUT, "pilot.jsonl" if c == "pilot" else "jobs.jsonl")
        done = {(r["v"], r["rep"]) for r in map(json.loads, open(pp))} if os.path.exists(pp) else set()
        if c == "pilot":
            jobs = [(v, 0) for v in pilot_villages()]
            w = 3
        else:
            reps = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0, 1]
            jobs = [(v, rep) for rep in reps for v in all_villages()]
            w = int(sys.argv[2]) if len(sys.argv) > 2 else 9
        jobs = sorted([j for j in jobs if j not in done], key=lambda j: -len(village(j[0])[0]))
        with Pool(w) as pool:
            for r in pool.imap_unordered(job, jobs):
                with open(pp, "a") as fh:
                    fh.write(json.dumps(r) + "\n")
