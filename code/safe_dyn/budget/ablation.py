"""Ablation of M3, wrong R, implied density (ideas/spec-ablation-wrongR-2026-12-08.md).  MAP only (Part D adds one NUTS fit).
python ablation.py fit <rep>               Part A variant fits (no-caste, no-features, density-only) at 10%, 20% and the 4 cold folds;
                                           rep 0 also Part D (round(0.2 n) survey, MAP + NUTS) -> results/ablation/fits_rep<rep>.npz/.json
python ablation.py density                 Part C (fits only) -> results/ablation/density.json
python ablation.py pilot [workers]         9 villages (3 smallest, 3 median, 3 largest), rep 0, with reproduction recomputes
                                           -> pilot.jsonl (gate + seconds only)
python ablation.py jobs [workers] [reps]   68 villages x reps -> jobs.jsonl

Reuse: survey-share's fits_rep<r>.npz (full model, alone, folds) and jobs.jsonl (oracle, L(empty), the R = 1.0 MAP-pooled,
observed-only and alone plans and scores). The pilot recomputes the reused plans and scores and compares them exactly."""
import os, sys, json, time
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")
from multiprocessing import get_context
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "cascade"))
from m3 import FREE, PAIRS, Bfull, stacked, _jax, fit_nuts  # noqa: E402
from run_budget import worlds, draws, M, NPLAN, NPLAN_OR, NSCORE, BUDGETS  # noqa: E402
from survey_share import SSurvey, SHARES, thin, pars_for, OUT as SS_OUT  # noqa: E402
from common import live_edges, cascade_sizes, greedy  # noqa: E402
from vmodel import village, kappa  # noqa: E402
from run3 import all_villages  # noqa: E402

OUT = os.path.join(HERE, "results", "ablation")
AD_OUT = os.path.join(HERE, "results", "adaptive")
VARIANTS = {"no-caste": (True, False), "no-features": (False, True), "density-only": (False, False)}   # (use beta, use B)
ASHARES = ["0", "10", "20"]                   # Part A survey shares; seed index si = SHARES.index(s) as in survey-share
RPLAN = [0.8, 1.0, 1.5]
RTRUE = [0.8, 1.0, 1.5]


def rtag(R):
    return int(round(10 * R))                  # 8, 10, 15 (int(10 * R) gives the same values)


# ---------------- variant fits ----------------
def model_v(svs, use_beta, use_B):
    import jax.numpy as jnp
    import numpyro, numpyro.distributions as dist
    vi, TX, Tc, TN, TY = stacked(svs)
    V = len(svs)
    free = jnp.array(FREE)

    def model():
        mu = numpyro.sample("mu", dist.Normal(0.0, 1.0))
        alpha = numpyro.sample("alpha", dist.Normal(mu, 1.0).expand([V]).to_event(1))
        eta = alpha[vi]
        if use_beta:
            beta = numpyro.sample("beta", dist.Normal(0.0, 1.0).expand([5]).to_event(1))
            eta = eta + TX @ beta
        if use_B:
            bf = numpyro.sample("Bfree", dist.Normal(0.0, 1.0).expand([len(FREE)]).to_event(1))
            eta = eta + jnp.zeros(len(PAIRS)).at[free].set(bf)[Tc]
        lam = jnp.exp(eta)
        numpyro.factor("lik", jnp.sum(TY * jnp.log(-jnp.expm1(-lam)) - (TN - TY) * lam))
    return model


def fit_map_v(svs, use_beta=True, use_B=True):
    """Joint MAP (L-BFGS-B, cold start as m3.fit_map). Removed blocks are returned as zeros."""
    jax = _jax()
    import jax.numpy as jnp
    from numpyro.infer.util import log_density
    from scipy.optimize import minimize
    model = model_v(svs, use_beta, use_B)
    V = len(svs)
    nb, nB = 5 * use_beta, len(FREE) * use_B

    def unpack(w):
        d = dict(alpha=w[:V], mu=w[V])
        if use_beta:
            d["beta"] = w[V + 1:V + 1 + nb]
        if use_B:
            d["Bfree"] = w[V + 1 + nb:V + 1 + nb + nB]
        return d

    f = jax.jit(jax.value_and_grad(lambda w: -log_density(model, (), {}, unpack(w))[0]))
    w0 = np.r_[np.full(V, -2.3), -2.3, np.zeros(nb), np.zeros(nB)]
    fun = lambda w: tuple(np.asarray(t, float) for t in f(jnp.asarray(w)))
    r = minimize(fun, w0, jac=True, method="L-BFGS-B", options=dict(maxiter=5000))
    g = fun(r.x)[1]
    d = {k: np.asarray(v) for k, v in unpack(r.x).items()}
    d.setdefault("beta", np.zeros(5)); d.setdefault("Bfree", np.zeros(len(FREE)))
    return d, dict(success=bool(r.success), nit=int(r.nit), fun=float(r.fun), gnorm=float(np.linalg.norm(g)), gmax=float(np.abs(g).max()))


def round_seen(v, rep):
    """Part D: survey-share's permutation [v, rep, 2031], first round(0.2 n) households (budget-M3's rounding)."""
    n = len(village(v)[0])
    return [int(i) for i in np.random.default_rng([v, rep, 2031]).permutation(n)[:int(round(0.2 * n))]]


def run_fit(rep):
    os.makedirs(OUT, exist_ok=True)
    vs = all_villages()
    ss = np.load(os.path.join(SS_OUT, f"fits_rep{rep}.npz"))
    assert list(ss["villages"]) == vs
    F = {v: int(k) for v, k in zip(vs, ss["fold"])}
    S = {st: [SSurvey(v, rep, float(st) / 100) for v in vs] for st in ("10", "20")}
    S0 = [SSurvey(v, rep, 0.0) for v in vs]
    sets = {"p10": S["10"], "p20": S["20"]}
    for k in range(4):
        sets[f"c{k}"] = [S0[j] if F[v] == k else S["20"][j] for j, v in enumerate(vs)]
    save, js = dict(villages=np.array(vs), fold=ss["fold"]), dict(rep=rep, fits={}, sec={}, checks={})
    # sanity: the full model through model_v must reproduce survey-share's MAP
    t = time.time()
    for tag in ("p10", "c0"):
        f, info = fit_map_v(sets[tag])
        js["checks"][f"full_via_model_v|{tag}"] = float(max(np.abs(f[q] - ss[f"{tag}_map_{q}"]).max() for q in ("alpha", "mu", "beta", "Bfree")))
    js["sec"]["checks"] = time.time() - t
    for name, (ub, uB) in VARIANTS.items():
        for tag, svs in sets.items():
            t = time.time()
            f, info = fit_map_v(svs, ub, uB)
            for q, val in f.items():
                save[f"{name}|{tag}|{q}"] = val
            js["fits"][f"{name}|{tag}"] = dict(info, mu=float(f["mu"]), alpha_mean=float(f["alpha"].mean()), alpha_sd=float(f["alpha"].std()),
                                               beta=f["beta"].tolist(), Bfree=f["Bfree"].tolist())
            js["sec"][f"{name}|{tag}"] = time.time() - t
            print(name, tag, info, round(float(f["mu"]), 3), flush=True)
    # reference values for the gate
    js["ref"] = {tag: dict(mu=float(ss[f"{tag}_map_mu"]), alpha_mean=float(ss[f"{tag}_map_alpha"].mean()), beta=ss[f"{tag}_map_beta"].tolist())
                 for tag in sets}
    if rep == 0:                                   # Part D
        t = time.time()
        SD = [SSurvey(v, rep, None, seen=round_seen(v, rep)) for v in vs]
        js["partD_n_diff"] = {int(v): int(SD[j].seen.sum()) - int(S["20"][j].seen.sum()) for j, v in enumerate(vs)}
        f, info = fit_map_v(SD)
        for q, val in f.items():
            save[f"D|map|{q}"] = val
        ns, div = fit_nuts(SD, seed=rep)          # same NUTS seed as survey-share's pooled 20% fit
        from numpyro.diagnostics import split_gelman_rubin
        flat, th = thin(ns)
        for q, val in th.items():
            save[f"D|nuts|{q}"] = val
        js["fits"]["D"] = dict(map=info, map_mu=float(f["mu"]), divergences=div,
                               rhat_max=max(float(np.max(split_gelman_rubin(ns[q]))) for q in ns),
                               nuts_mu=(float(flat["mu"].mean()), float(flat["mu"].std())))
        js["sec"]["D"] = time.time() - t
        print("D", js["fits"]["D"], flush=True)
    np.savez_compressed(os.path.join(OUT, f"fits_rep{rep}.npz"), **save)
    json.dump(js, open(os.path.join(OUT, f"fits_rep{rep}.json"), "w"), indent=1)


def vpars(z, name, tag, j):
    return [(float(z[f"{name}|{tag}|alpha"][j]), z[f"{name}|{tag}|beta"], Bfull(z[f"{name}|{tag}|Bfree"]))] * M


# ---------------- Part C: implied density ----------------
def implied_deg(S, al, be, B):
    p = -np.expm1(-np.exp(S.eta_pairs(al, be, B)))
    return 2.0 * p.sum() / S.n


def run_density():
    vs = all_villages()
    S = {v: SSurvey(v, 0, 0.0) for v in vs}          # covariates only; the survey does not enter
    true = {v: float(village(v)[0].sum() / len(village(v)[0])) for v in vs}
    out = dict(true_mean_degree={int(v): true[v] for v in vs}, ratio={})

    def add(key, ratios):
        out["ratio"].setdefault(key, []).extend(ratios)

    for rep in (0, 1):
        ss = np.load(os.path.join(SS_OUT, f"fits_rep{rep}.npz"))
        fold = {v: int(k) for v, k in zip(vs, ss["fold"])}
        for j, v in enumerate(vs):
            for st in ("5", "10", "20", "40", "0"):
                tag = f"c{fold[v]}" if st == "0" else f"p{st}"
                (al, be, B) = pars_for(ss, tag, "map", j)[0]
                add(f"ss-MAP|{st}", [implied_deg(S[v], al, be, B) / true[v]])
                nd = [implied_deg(S[v], *x) for x in pars_for(ss, tag, "nuts", j)]
                add(f"ss-NUTS|{st}", [float(np.mean(nd)) / true[v]])
        ad = np.load(os.path.join(AD_OUT, f"fits_rep{rep}.npz"))
        for rule in ("random", "hub-first", "plan-check", "snowball"):
            for k, lab in ((2, "10"), (4, "15"), (6, "20")):
                add(f"adaptive-{rule}|{lab}", [implied_deg(S[v], float(ad[f"{rule}|r{k}|alpha"][j]), ad[f"{rule}|r{k}|beta"],
                                                           Bfull(ad[f"{rule}|r{k}|Bfree"])) / true[v] for j, v in enumerate(vs)])
        fp = os.path.join(OUT, f"fits_rep{rep}.npz")
        if os.path.exists(fp):
            ab = np.load(fp)
            for name in VARIANTS:
                for st in ASHARES:
                    add(f"ablation-{name}|{st}", [implied_deg(S[v], *vpars(ab, name, f"c{fold[v]}" if st == "0" else f"p{st}", j)[0]) / true[v]
                                                  for j, v in enumerate(vs)])
    summ = {}
    for key, r in out["ratio"].items():
        r = np.array(r)
        summ[key] = dict(n=len(r), median=float(np.median(r)), q25=float(np.quantile(r, 0.25)), q75=float(np.quantile(r, 0.75)),
                         mean=float(r.mean()), within10=float(np.mean(np.abs(r - 1) <= 0.10)))
    out["summary"] = summ
    json.dump(out, open(os.path.join(OUT, "density.json"), "w"), indent=1)
    for key, s in summ.items():
        print(f"{key:32s} median {s['median']:.3f} IQR [{s['q25']:.3f}, {s['q75']:.3f}] within10 {s['within10']:.2f} (n {s['n']})")


# ---------------- planner jobs ----------------
SSJOBS = {}


def load_ss():
    for r in map(json.loads, open(os.path.join(SS_OUT, "jobs.jsonl"))):
        SSJOBS[(r["v"], r["rep"])] = r


def job(args):
    v, rep, verify = args
    t0 = time.time()
    old = SSJOBS[(v, rep)]
    ss = np.load(os.path.join(SS_OUT, f"fits_rep{rep}.npz"))
    ab = np.load(os.path.join(OUT, f"fits_rep{rep}.npz"))
    vs = list(ss["villages"])
    j = vs.index(v)
    fold = int(ss["fold"][j])
    A, _ = village(v)
    n = len(A)
    kap = kappa(A)
    pR = lambda R: R / (kap - 1)
    ns = max(2, int(round(0.03 * n)))
    kmax = int(np.ceil(0.15 * n))
    ncand = max(40, 2 * kmax)
    thr = 0.25 * n
    Ks = [int(np.ceil(b * n)) for b in BUDGETS]
    Up, Sp = draws(n, NPLAN, ns, np.random.default_rng([v, rep, 10, 1]))        # planning draws: R = 1.0 seed for every R_plan
    score_fn = {}
    for R in RTRUE:
        Us, Ss = draws(n, NSCORE, ns, np.random.default_rng([v, rep, rtag(R), 2]))
        LEt = live_edges(A[None].astype(float), Us, pR(R))
        score_fn[R] = (LEt, Ss)

    def sc(R, S):
        LEt, Ss = score_fn[R]
        x = cascade_sizes(LEt, Ss, n, S)
        return dict(mean=float(x.mean()), bad=float(np.mean(x > thr)))

    scores = lambda R, order: {str(K): sc(R, order[:K]) for K in Ks}
    gr = lambda LE, cands: [int(i) for i in greedy(LE, Sp, n, cands, kmax, thr, "mean")[-1]]
    res = dict(v=v, rep=rep, n=n, Ks=Ks, fold=fold, kappa=float(kap), A={}, B={}, D={}, sec={}, gate={})
    # L(empty) at R = 1.0 must match survey-share; the oracle and L(empty) at R = 1.0 are reused
    res["empty"] = {str(R): sc(R, []) for R in RTRUE}
    res["gate"]["empty_10_equal"] = bool(res["empty"]["1.0"]["mean"] == old["empty"]["mean"])
    res["oracle"] = {"1.0": old["arms"]["oracle"]}
    for R in (0.8, 1.5):
        t = time.time()
        Uo, So = draws(n, NPLAN_OR, ns, np.random.default_rng([v, rep, rtag(R), 3]))
        o = [int(i) for i in greedy(live_edges(A[None].astype(float), Uo, pR(R)), So, n,
                                    [int(i) for i in np.argsort(-A.sum(1))[:ncand]], kmax, thr, "mean")[-1]]
        res["oracle"][str(R)] = dict(order=o, scores=scores(R, o)); res["sec"][f"oracle@{R}"] = time.time() - t
    if verify:
        t = time.time()
        Uo, So = draws(n, NPLAN_OR, ns, np.random.default_rng([v, rep, 10, 3]))
        o = [int(i) for i in greedy(live_edges(A[None].astype(float), Uo, pR(1.0)), So, n,
                                    [int(i) for i in np.argsort(-A.sum(1))[:ncand]], kmax, thr, "mean")[-1]]
        res["gate"]["oracle_10_order_equal"] = o == old["arms"]["oracle"]["order"]
        res["sec"]["verify-oracle"] = time.time() - t
    # ---- Part A ----
    for st in ASHARES:
        si = SHARES.index(float(st) / 100)
        S = SSurvey(v, rep, float(st) / 100)
        res["gate"][f"seen{st}_equal"] = [int(i) for i in np.flatnonzero(S.seen)] == old["seen"][st]
        tag = f"c{fold}" if st == "0" else f"p{st}"
        cell = res["A"].setdefault(st, {})
        # full model: Ek (and, when verifying, the plan) with survey-share's worlds seed
        t = time.time()
        W, Ek = worlds(S, pars_for(ss, tag, "map", j), np.random.default_rng([v, rep, 13, si]))
        er = [int(i) for i in np.argsort(-Ek, kind="stable")[:kmax]]
        cell["Ek-rank"] = dict(order=er, scores=scores(1.0, er))
        if verify:
            o = gr(live_edges(W, Up, pR(1.0)), [int(i) for i in np.argsort(-Ek)[:ncand]])
            res["gate"][f"MAP-pooled{st}_order_equal"] = o == old["arms"][st]["MAP-pooled"]["order"]
            res["gate"][f"MAP-pooled{st}_scores_equal"] = scores(1.0, o) == old["arms"][st]["MAP-pooled"]["scores"]
            res["sec"][f"verify-full@{st}"] = time.time() - t
        del W
        for name in VARIANTS:
            t = time.time()
            W, Ek = worlds(S, vpars(ab, name, tag, j), np.random.default_rng([v, rep, 13, si]))
            o = gr(live_edges(W, Up, pR(1.0)), [int(i) for i in np.argsort(-Ek)[:ncand]])
            cell[name] = dict(order=o, scores=scores(1.0, o)); res["sec"][f"{name}@{st}"] = time.time() - t
            del W
    # ---- Part B: 10% survey, R_plan x R_true ----
    S = SSurvey(v, rep, 0.10)
    si = SHARES.index(0.10)
    W, Ek = worlds(S, pars_for(ss, "p10", "map", j), np.random.default_rng([v, rep, 13, si]))
    cm = [int(i) for i in np.argsort(-Ek)[:ncand]]
    obs = S.AS.sum(1)
    co = [int(i) for i in np.argsort(-obs)[:ncand]]
    for Rp in RPLAN:
        for arm, LEsrc, cands in (("MAP-pooled", W, cm), ("observed", S.AS[None].astype(float), co)):
            key = f"{arm}|{Rp}"
            if Rp == 1.0 and not verify:
                o = old["arms"]["10"][arm]["order"]
            else:
                t = time.time()
                o = gr(live_edges(LEsrc, Up, pR(Rp)), cands)
                res["sec"][f"B:{key}"] = time.time() - t
                if Rp == 1.0:
                    res["gate"][f"B:{arm}|1.0_order_equal"] = o == old["arms"]["10"][arm]["order"]
            res["B"][key] = dict(order=o, scores={str(Rt): scores(Rt, o) for Rt in RTRUE})
            if Rp == 1.0:
                res["gate"][f"B:{arm}|1.0_scores_equal"] = res["B"][key]["scores"]["1.0"] == old["arms"]["10"][arm]["scores"]
    del W
    # ---- Part D: round(0.2 n) survey, NUTS-pooled (rep 0) ----
    if rep == 0 and "D|nuts|alpha" in ab.files:
        t = time.time()
        SD = SSurvey(v, rep, None, seen=round_seen(v, rep))
        pars = [(float(ab["D|nuts|alpha"][m, j]), ab["D|nuts|beta"][m], Bfull(ab["D|nuts|Bfree"][m])) for m in range(M)]
        W, Ek = worlds(SD, pars, np.random.default_rng([v, rep, 13, SHARES.index(0.20)]))
        o = gr(live_edges(W, Up, pR(1.0)), [int(i) for i in np.argsort(-Ek)[:ncand]])
        res["D"] = dict(n_seen=int(SD.seen.sum()), n_seen_ceil=len(old["seen"]["20"]), order=o, scores=scores(1.0, o))
        res["sec"]["D"] = time.time() - t
        del W
    res["t"] = time.time() - t0
    res["t_noverify"] = res["t"] - sum(s for k, s in res["sec"].items() if k.startswith("verify")) \
        - (sum(s for k, s in res["sec"].items() if k.startswith("B:") and k.endswith("|1.0")) if verify else 0.0)
    print(f"v{v} rep{rep} n{n} {res['t']:.0f}s", flush=True)
    return res


def pilot_villages():
    vs = sorted(all_villages(), key=lambda v: (len(village(v)[0]), v))
    m = len(vs) // 2
    return vs[:3] + vs[m - 1:m + 2] + vs[-3:]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    c = sys.argv[1]
    if c == "fit":
        run_fit(int(sys.argv[2]))
    elif c == "density":
        run_density()
    elif c in ("pilot", "jobs"):
        load_ss()
        pp = os.path.join(OUT, "pilot.jsonl" if c == "pilot" else "jobs.jsonl")
        done = {(r["v"], r["rep"]) for r in map(json.loads, open(pp))} if os.path.exists(pp) else set()
        w = int(sys.argv[2]) if len(sys.argv) > 2 else 9
        if c == "pilot":
            jobs = [(v, 0, True) for v in pilot_villages()]
        else:
            reps = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0, 1]
            jobs = [(v, rep, False) for rep in reps for v in all_villages()]
        jobs = sorted([x for x in jobs if (x[0], x[1]) not in done], key=lambda x: -len(village(x[0])[0]))
        with get_context("fork").Pool(w) as pool:
            for r in pool.imap_unordered(job, jobs):
                with open(pp, "a") as fh:
                    fh.write(json.dumps(r) + "\n")
