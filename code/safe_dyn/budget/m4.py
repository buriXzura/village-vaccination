"""Run 3 of ideas/spec-overnight-2026-12-15.md: model M4 = M3 + village-varying caste mixing B_v + household sociability theta.
  log lam_ij = alpha_v + beta.(z_i + z_j) + B_v[c_i, c_j] + theta_i + theta_j,  A_ij ~ Bern(1 - exp(-lam_ij))
  B_v,free = B_free + tau_B * eps_v (non-centred), eps_v ~ N(0, I); B[OBC,OBC] = 0 in every village; B_free ~ N(0, 1); tau_B ~ HalfNormal(0.5)
  theta_i = sigma_th * u_i (non-centred), u_i ~ N(0, 1); sigma_th ~ HalfNormal(0.5)
  alpha_v ~ N(mu, 1), mu ~ N(0, 1), beta ~ N(0, I)  (as M3, centred alpha as in m3.py)
M4 uses per-pair terms over the observed pairs; M4-lite (no theta) uses survey-share's aggregated pair types.
python m4.py pilot [full|lite]        3 villages (survey-share pilot villages), rep 0: NUTS timing + full-data gradient timing -> projection
python m4.py fit <rep> [full|lite]    NUTS, 4 chains x (1000 warmup + 1000 draws), 68 villages, 20% surveys -> results/m4/fit_<kind>_rep<rep>.npz/.json
python m4.py jobs <kind> [workers]    scoring jobs -> results/m4/jobs_<kind>.jsonl
python m4.py summary <kind>"""
import os, sys, json, time
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")
from multiprocessing import get_context
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from m3 import FREE, PAIRS, Bfull, _jax  # noqa: E402
from survey_share import SSurvey, pilot_villages, OUT as SS_OUT  # noqa: E402
from run_budget import draws, M, NPLAN, NSCORE, BUDGETS  # noqa: E402
from common import make_draws, live_edges, cascade_sizes, greedy  # noqa: E402
from vmodel import village, kappa  # noqa: E402
from run3 import all_villages, r0p_world, DELTA, KMAX, NCAND, R_PLAN, R_EVAL  # noqa: E402

OUT = os.path.join(HERE, "results", "m4")
SHARE, RS, R_FD = 0.20, [1.0, 1.2], 1.0
NF = len(FREE)
DIAG = ("mu", "beta", "Bfree", "tau_B", "sigma_th")


# ---------------- data ----------------
def data(svs, kind):
    if kind == "lite":
        vi = np.concatenate([np.full(len(s.TN), j) for j, s in enumerate(svs)])
        return dict(vi=vi, X=np.vstack([s.TX for s in svs]), c=np.concatenate([s.Tc for s in svs]),
                    N=np.concatenate([s.TN for s in svs]), Y=np.concatenate([s.TY for s in svs]), V=len(svs), NT=0)
    off = np.r_[0, np.cumsum([s.n for s in svs])]
    parts = dict(vi=[], gi=[], gj=[], X=[], c=[], Y=[])
    for j, s in enumerate(svs):
        i, k = s.iu[0][s.sp], s.iu[1][s.sp]
        parts["vi"].append(np.full(len(i), j)); parts["gi"].append(i + off[j]); parts["gj"].append(k + off[j])
        parts["X"].append(s.Xp[s.sp]); parts["c"].append(s.cp[s.sp]); parts["Y"].append(s.A[i, k].astype(float))
    d = {k: np.concatenate(v) for k, v in parts.items()}
    d["X"] = d["X"].astype(float)
    return dict(d, N=np.ones(len(d["Y"])), V=len(svs), NT=int(off[-1]), off=off)


def model_fn(d, kind):
    import jax.numpy as jnp
    import numpyro, numpyro.distributions as dist
    V, NT = d["V"], d["NT"]
    vi, X, c, N, Y = (jnp.asarray(d[k]) for k in ("vi", "X", "c", "N", "Y"))
    free = jnp.array(FREE)
    if kind == "full":
        gi, gj = jnp.asarray(d["gi"]), jnp.asarray(d["gj"])

    def model():
        mu = numpyro.sample("mu", dist.Normal(0.0, 1.0))
        alpha = numpyro.sample("alpha", dist.Normal(mu, 1.0).expand([V]).to_event(1))
        beta = numpyro.sample("beta", dist.Normal(0.0, 1.0).expand([5]).to_event(1))
        bf = numpyro.sample("Bfree", dist.Normal(0.0, 1.0).expand([NF]).to_event(1))
        tau = numpyro.sample("tau_B", dist.HalfNormal(0.5))
        eps = numpyro.sample("eps_B", dist.Normal(0.0, 1.0).expand([V, NF]).to_event(2))
        Bv = jnp.zeros((V, len(PAIRS))).at[:, free].set(bf[None, :] + tau * eps)
        eta = alpha[vi] + X @ beta + Bv[vi, c]
        if kind == "full":
            sig = numpyro.sample("sigma_th", dist.HalfNormal(0.5))
            u = numpyro.sample("u_th", dist.Normal(0.0, 1.0).expand([NT]).to_event(1))
            th = sig * u
            eta = eta + th[gi] + th[gj]
        lam = jnp.exp(eta)
        numpyro.factor("lik", jnp.sum(Y * jnp.log(-jnp.expm1(-lam)) - (N - Y) * lam))
    return model


def run_nuts(d, kind, seed, warmup=1000, samples=1000, chains=4):
    jax = _jax()
    import numpyro
    numpyro.set_host_device_count(4)
    from numpyro.infer import MCMC, NUTS
    mc = MCMC(NUTS(model_fn(d, kind), target_accept_prob=0.9), num_warmup=warmup, num_samples=samples, num_chains=chains,
              chain_method="parallel", progress_bar=False)
    t = time.time()
    mc.run(jax.random.PRNGKey(seed), extra_fields=("diverging", "num_steps"))
    sec = time.time() - t
    s = {k: np.asarray(v) for k, v in mc.get_samples(group_by_chain=True).items()}
    ex = mc.get_extra_fields()
    return s, dict(divergences=int(np.sum(ex["diverging"])), mean_steps=float(np.mean(ex["num_steps"])),
                   max_steps=int(np.max(ex["num_steps"])), seconds=sec)


def diagnostics(s):
    from numpyro.diagnostics import split_gelman_rubin, effective_sample_size
    out = {}
    for k in DIAG:
        if k in s:
            r, e = np.atleast_1d(split_gelman_rubin(s[k])), np.atleast_1d(effective_sample_size(s[k]))
            out[k] = dict(rhat_max=float(np.max(r)), ess_min=float(np.min(e)))
    out["pass"] = all(x["rhat_max"] < 1.01 and x["ess_min"] > 400 for x in out.values())
    return out


def grad_time(d, kind, reps=20):
    """Seconds per log-density gradient on data d (jit, after warm-up)."""
    jax = _jax()
    import jax.numpy as jnp
    from numpyro.infer.util import initialize_model
    info = initialize_model(jax.random.PRNGKey(0), model_fn(d, kind))
    pe = info.potential_fn
    g = jax.jit(jax.grad(pe))
    x = info.param_info.z
    jax.block_until_ready(g(x))
    t = time.time()
    for _ in range(reps):
        jax.block_until_ready(g(x))
    return (time.time() - t) / reps


def pilot(kind):
    os.makedirs(OUT, exist_ok=True)
    vs = all_villages()
    pv = pilot_villages()
    d3 = data([SSurvey(v, 0, SHARE) for v in pv], kind)
    s, info = run_nuts(d3, kind, seed=0)
    g3 = grad_time(d3, kind)
    dall = data([SSurvey(v, 0, SHARE) for v in vs], kind)
    gall = grad_time(dall, kind)
    iters = 2000
    proj = gall * info["mean_steps"] * iters            # 4 chains in parallel on 4 devices: wall ~ one chain
    res = dict(kind=kind, villages=pv, pilot_nuts=info, diag=diagnostics(s), grad_sec_3=g3, grad_sec_68=gall,
               n_terms_3=int(len(d3["Y"])), n_terms_68=int(len(dall["Y"])), projected_hours_68=proj / 3600,
               projection_rule="grad time on all 68 villages x mean leapfrog steps per iteration in the 3-village pilot x 2000 iterations")
    json.dump(res, open(os.path.join(OUT, f"pilot_{kind}.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


def run_fit(rep, kind):
    os.makedirs(OUT, exist_ok=True)
    vs = all_villages()
    svs = [SSurvey(v, rep, SHARE) for v in vs]
    d = data(svs, kind)
    s, info = run_nuts(d, kind, seed=rep)
    dg = diagnostics(s)
    flat = {k: v.reshape(-1, *v.shape[2:]) for k, v in s.items()}
    idx = np.linspace(0, len(flat["mu"]) - 1, M).astype(int)
    save = dict(villages=np.array(vs))
    for k, v in flat.items():
        if k in ("u_th", "eps_B"):
            continue
        save[k] = v[idx]
        save[k + "_all"] = v if v.ndim <= 2 and v.size <= 5e5 else v[idx]
    Bv = flat["Bfree"][:, None, :] + flat["tau_B"][:, None, None] * flat["eps_B"]
    save["Bv_free"] = Bv[idx]
    if kind == "full":
        save["theta"] = (flat["sigma_th"][:, None] * flat["u_th"])[idx]
        save["off"] = d["off"]
    np.savez_compressed(os.path.join(OUT, f"fit_{kind}_rep{rep}.npz"), **save)
    js = dict(rep=rep, kind=kind, nuts=info, diag=dg, n_terms=int(len(d["Y"])),
              tau_B=dict(median=float(np.median(flat["tau_B"])), q10=float(np.quantile(flat["tau_B"], 0.1)), q90=float(np.quantile(flat["tau_B"], 0.9))))
    if kind == "full":
        js["sigma_th"] = dict(median=float(np.median(flat["sigma_th"])), q10=float(np.quantile(flat["sigma_th"], 0.1)),
                              q90=float(np.quantile(flat["sigma_th"], 0.9)))
    json.dump(js, open(os.path.join(OUT, f"fit_{kind}_rep{rep}.json"), "w"), indent=1)
    print(json.dumps({k: js[k] for k in ("nuts", "diag")}, indent=1), flush=True)    # tau_B / sigma_th not printed before prereg


# ---------------- worlds from M4 draws ----------------
def m4_worlds(S, z, j, kind, rng):
    """M worlds (seen ties fixed, hidden ties drawn) and analytic E[degree], as run_budget.worlds."""
    n, hid = S.n, ~S.sp
    i, k = S.iu
    z = {q: z[q] for q in ("alpha", "Bv_free", "beta") + (("theta", "off") if kind == "full" else ())}   # load once
    seen_a = S.A[S.iu][S.sp]
    out = np.empty((M, n, n)); Ek = np.zeros(n); P_all = []
    for m in range(M):
        B = Bfull(z["Bv_free"][m, j])
        eta = float(z["alpha"][m, j]) + S.Xp @ z["beta"][m] + B[S.cp]
        if kind == "full":
            th = z["theta"][m, int(z["off"][j]):int(z["off"][j]) + n]
            eta = eta + th[i] + th[k]
        p = -np.expm1(-np.exp(eta))
        w = np.zeros(len(p)); w[S.sp] = seen_a; w[hid] = rng.random(hid.sum()) < p[hid]
        W = np.zeros((n, n)); W[S.iu] = w; out[m] = W + W.T
        P = np.zeros((n, n)); P[S.iu] = np.where(hid, p, 0); P = P + P.T
        Ek += P.sum(1) / M; P_all.append(P.sum(1))
    return out, S.AS.sum(1) + Ek, np.array(P_all)


def m3_hidden(S, zs, j):
    """Per M3-NUTS draw: hidden expected degree per household (for coverage)."""
    from survey_share import pars_for
    out = []
    for al, be, B in pars_for(zs, "p20", "nuts", j):
        p = -np.expm1(-np.exp(S.eta_pairs(al, be, B)))
        P = np.zeros((S.n, S.n)); P[S.iu] = np.where(~S.sp, p, 0); out.append((P + P.T).sum(1))
    return np.array(out)


def coverage(S, hidden):
    """run3.calib style: per draw, expected degree = seen ties + hidden expected ties; mean degree and kappa (no Poisson term);
    80% interval of the draws vs the truth."""
    A = S.A; Ek = S.AS.sum(1)[None, :] + hidden
    md = Ek.mean(1); kn = (Ek ** 2).mean(1) / Ek.mean(1)
    k = A.sum(1).astype(float)
    out = {}
    for name, s, t in (("meandeg", md, k.mean()), ("kappa", kn, kappa(A))):
        out[name] = dict(truth=float(t), mean=float(s.mean()), in80=bool(np.quantile(s, 0.1) <= t <= np.quantile(s, 0.9)))
    return out


def job(args):
    v, rep, kind = args[:3]
    pilot = len(args) > 3 and args[3]
    t0 = time.time()
    z = np.load(os.path.join(OUT, f"fit_{kind}_rep{rep}.npz"))
    zs = np.load(os.path.join(SS_OUT, f"fits_rep{rep}.npz"))
    vs = list(z["villages"]); j = vs.index(v)
    S = SSurvey(v, rep, SHARE)
    A, n = S.A, S.n
    res = dict(v=v, rep=rep, kind=kind, n=n, fd={}, safety={}, cov={}, gate={}, sec={})
    W, Ek, hid = m4_worlds(S, z, j, kind, np.random.default_rng([v, rep, 13, 3]))
    res["cov"]["M4"] = coverage(S, hid)
    res["cov"]["M3-NUTS"] = coverage(S, m3_hidden(S, zs, j))
    # (i) fixed doses, as survey-share's job (R = 1, 'mean' greedy, its draws, candidates, budgets)
    t = time.time()
    p = R_FD / (kappa(A) - 1)
    ns = max(2, int(round(0.03 * n))); kmax = int(np.ceil(0.15 * n)); ncand = max(40, 2 * kmax); thr = 0.25 * n
    Ks = [int(np.ceil(b * n)) for b in BUDGETS]
    Up, Sp = draws(n, NPLAN, ns, np.random.default_rng([v, rep, int(10 * R_FD), 1]))
    Us, Ss = draws(n, NSCORE, ns, np.random.default_rng([v, rep, int(10 * R_FD), 2]))
    LEt = live_edges(A[None].astype(float), Us, p)
    sc = lambda St: float(cascade_sizes(LEt, Ss, n, St).mean())
    o = [int(i) for i in greedy(live_edges(W, Up, p), Sp, n, [int(i) for i in np.argsort(-Ek)[:ncand]], kmax, thr, "mean")[-1]]
    res["fd"] = dict(order=o, scores={str(K): sc(o[:K]) for K in Ks}, Ks=Ks, empty=sc([]))
    res["sec"]["fd"] = time.time() - t
    # (ii) safety, exactly as Run 1 (safety_m3.job)
    O, seen = S.O, S.seen
    cands = [int(i) for i in np.argsort(-np.where(O, A, 0).sum(1))[:NCAND]]
    for R in RS:
        t = time.time()
        p = R / (kappa(A) - 1); thr = 0.25 * n
        Up3, Sp3 = make_draws(n, R_PLAN, np.random.default_rng([v, rep, int(10 * R), 1, 0, 20]))
        Ue, Se = make_draws(n, R_EVAL, np.random.default_rng([v, rep, int(10 * R), 2, 0, 20]))
        LEt3 = live_edges(A[None].astype(float), Ue, p)
        bad = lambda LE, St, rem: float(np.mean(cascade_sizes(LE, St, n, rem) > thr))
        LEp, LEe = live_edges(W, Up3, p), live_edges(W, Ue, p)
        sets = greedy(LEp, Sp3, n, cands, KMAX, thr, "bad")
        own = [bad(LEe, Se, s) for s in sets]; tru = [bad(LEt3, Se, s) for s in sets]
        ok = [i for i, x in enumerate(own) if x <= DELTA]; ki = ok[0] if ok else KMAX - 1
        res["safety"][str(R)] = dict(order=[int(x) for x in sets[-1]], own=own, truth=tru, k=ki + 1, feasible=bool(ok),
                                     own_bad=own[ki], truth_bad=tru[ki], own_none=bad(LEe, Se, []))
        res["sec"][f"safety_{R}"] = time.time() - t
    ss = ssjob(v, rep)
    if pilot:
        # gate: the fixed-dose path given M3-NUTS draws reproduces survey-share's NUTS-pooled@20 order
        from survey_share import pars_for
        from run_budget import worlds
        p1 = R_FD / (kappa(A) - 1); thr1 = 0.25 * n
        W3, Ek3 = worlds(S, pars_for(zs, "p20", "nuts", j), np.random.default_rng([v, rep, 13, 3]))
        o3 = [int(i) for i in greedy(live_edges(W3, Up, p1), Sp, n, [int(i) for i in np.argsort(-Ek3)[:ncand]], kmax, thr1, "mean")[-1]]
        res["gate"]["fd_path_reproduces_ss_NUTS"] = o3 == ss["arms"]["20"]["NUTS-pooled"]["order"]
    res["gate"]["empty_equals_survey_share"] = abs(res["fd"]["empty"] - ss["empty"]["mean"]) < 1e-12
    res["gate"]["seen_equals_survey_share"] = [int(i) for i in np.flatnonzero(seen)] == ss["seen"]["20"]
    res["t"] = time.time() - t0
    if pilot:
        res["fd"], res["safety"], res["cov"] = {}, {}, {}
    print(f"v{v} rep{rep} {kind} n{n} {res['t']:.0f}s " + (json.dumps(res["gate"]) if pilot else ""), flush=True)
    return res


_SS = {}


def ssjob(v, rep):
    if not _SS:
        for r in map(json.loads, open(os.path.join(SS_OUT, "jobs.jsonl"))):
            _SS[(r["v"], r["rep"])] = dict(empty=r["empty"], seen=r["seen"], arms={"20": {"NUTS-pooled": r["arms"]["20"]["NUTS-pooled"]}})
    return _SS[(v, rep)]


def summary(kind):
    from summ_budget import vboot
    rows = [json.loads(l) for l in open(os.path.join(OUT, f"jobs_{kind}.jsonl"))]
    ssj = {(r["v"], r["rep"]): r for r in map(json.loads, open(os.path.join(SS_OUT, "jobs.jsonl")))}
    s1 = {(r["v"], r["rep"], r["R"]): r for r in map(json.loads, open(os.path.join(HERE, "results", "safety_m3", "jobs.jsonl")))}
    out = dict(kind=kind, n_jobs=len(rows), regret={}, diff={}, unsafe={}, cov={}, fits={})

    def reg(x, arm, bi):
        K = str(x["fd"]["Ks"][bi]); s = ssj[(x["v"], x["rep"])]
        lo = s["arms"]["oracle"]["scores"][K]["mean"]; L0 = s["empty"]["mean"]
        if L0 - lo <= 0:
            return None
        L = x["fd"]["scores"][K] if arm == "M4" else s["arms"]["20"]["NUTS-pooled"]["scores"][K]["mean"]
        return (L - lo) / (L0 - lo)
    sub = lambda a, b: None if a is None or b is None else a - b
    mci = lambda rs, f: (lambda vals: dict(mean=float(np.mean(vals)), se=vboot(rs, f), n=len(vals)))([y for y in map(f, rs) if y is not None])
    for bi, b in ((0, 5), (1, 10)):
        for a in ("M4", "M3-NUTS"):
            out["regret"][f"b{b}|{a}"] = mci(rows, lambda x, a=a, bi=bi: reg(x, a, bi))
        out["diff"][f"b{b}|M4-M3"] = mci(rows, lambda x, bi=bi: sub(reg(x, "M4", bi), reg(x, "M3-NUTS", bi)))
    srows = [dict(v=x["v"], rep=x["rep"], R=float(R), m4=x["safety"][R], m3=s1[(x["v"], x["rep"], float(R))]["arm"]["M3-NUTS"])
             for x in rows for R in x["safety"]]
    un = lambda d: float(d["truth_bad"] > 0.12)
    out["unsafe"]["M4"] = mci(srows, lambda r: un(r["m4"])); out["unsafe"]["M3-NUTS"] = mci(srows, lambda r: un(r["m3"]))
    out["diff"]["unsafe|M4-M3"] = mci(srows, lambda r: un(r["m4"]) - un(r["m3"]))
    out["k"] = {a: mci(srows, lambda r, a=a: r[a]["k"]) for a in ("m4", "m3")}
    out["infeasible"] = {a: mci(srows, lambda r, a=a: float(not r[a]["feasible"])) for a in ("m4", "m3")}
    for q in ("meandeg", "kappa"):
        for a in ("M4", "M3-NUTS"):
            out["cov"][f"{q}|{a}"] = mci(rows, lambda x, a=a, q=q: float(x["cov"][a][q]["in80"]))
    fj = [json.load(open(os.path.join(OUT, f"fit_{kind}_rep{r}.json"))) for r in sorted({x["rep"] for x in rows})]
    out["fits"] = fj
    V = {}
    d = out["diff"]["b10|M4-M3"]; V["H1"] = dict(diff=d, holds=bool(abs(d["mean"]) <= 0.01))
    d = out["diff"]["unsafe|M4-M3"]; V["H2"] = dict(diff=d, holds=bool(-d["mean"] > 2 * d["se"]))
    c4, c3 = out["cov"]["kappa|M4"], out["cov"]["kappa|M3-NUTS"]; V["H3"] = dict(m4=c4, m3=c3, holds=bool(c4["mean"] > c3["mean"]))
    tm = [f["tau_B"]["median"] for f in fj]; V["H4"] = dict(tau_B_median=tm, holds=bool(all(0.2 <= t <= 0.6 for t in tm)))
    out["predictions"] = V
    out["verdicts"] = {k: ("SUPPORTED" if x["holds"] else "NOT SUPPORTED") for k, x in V.items()}
    json.dump(out, open(os.path.join(OUT, f"summary_{kind}.json"), "w"), indent=1)
    print(json.dumps(out["verdicts"]), json.dumps({k: out[k] for k in ("regret", "diff", "unsafe", "k", "infeasible", "cov")}, indent=1))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    c = sys.argv[1]
    if c == "pilot":
        pilot(sys.argv[2] if len(sys.argv) > 2 else "full")
    elif c == "fit":
        run_fit(int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "full")
    elif c == "summary":
        summary(sys.argv[2])
    elif c in ("jobs", "jobpilot"):
        kind = sys.argv[2]; w = int(sys.argv[3]) if len(sys.argv) > 3 else 4
        reps = [r for r in (0, 1) if os.path.exists(os.path.join(OUT, f"fit_{kind}_rep{r}.npz"))]
        if c == "jobpilot":
            pp = os.path.join(OUT, f"jobpilot_{kind}.jsonl"); jobs = [(v, 0, kind, True) for v in pilot_villages()]
        else:
            pp = os.path.join(OUT, f"jobs_{kind}.jsonl")
            done = {(r["v"], r["rep"]) for r in map(json.loads, open(pp))} if os.path.exists(pp) else set()
            jobs = [(v, rep, kind) for rep in reps for v in all_villages() if (v, rep) not in done]
        jobs.sort(key=lambda x: -len(village(x[0])[0]))
        with get_context("fork").Pool(w) as pool:
            for r in pool.imap_unordered(job, jobs):
                with open(pp, "a") as fh:
                    fh.write(json.dumps(r) + "\n")
