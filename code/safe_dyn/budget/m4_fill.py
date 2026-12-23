"""ideas/spec-m4-fill-2026-12-15.md: fill the M4 table.
Part A (20% random survey): M4-MAP (joint MAP of full M4) and M4-plug (NUTS posterior means) -> fixed doses + safety, scored exactly as m4.job.
Part B (5%, 10% random surveys): M4-NUTS (new fits) and M4-MAP -> fixed doses only.
MAP: mode of the posterior density in M4's own (non-centred) parameters, tau_B and sigma_th on the constrained scale (optimised as log,
no Jacobian), as m3.fit_map uses numpyro's log_density; L-BFGS-B, maxiter 20000, maxfun 1e6, ftol 1e-12, gtol 1e-6; 3 starts (NUTS means, default, jittered default).
Point-estimate worlds: the same plug-in parameters for all M = 100 worlds, hidden ties drawn with the NUTS arm's world seeds [v, rep, 13, si].
python m4_fill.py fit <share> <rep>      NUTS (share 0.05 / 0.10)            -> results/m4_fill/fit_s<5|10>_rep<rep>.npz/.json
python m4_fill.py map <share> <rep>      joint MAP, 3 starts                  -> results/m4_fill/map_s<..>_rep<rep>.npz/.json
python m4_fill.py pilot [workers]        pilot villages x rep 0, all (share, arm) jobs; gates + seconds only
python m4_fill.py jobs [workers]         -> results/m4_fill/jobs.jsonl
python m4_fill.py summary"""
import os, sys, json, time
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")
from multiprocessing import get_context
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m4  # noqa: E402
from m4 import data, model_fn, run_nuts, diagnostics, m4_worlds, NF  # noqa: E402
from m3 import Bfull, _jax  # noqa: E402
from survey_share import SSurvey, pilot_villages, SHARES, OUT as SS_OUT  # noqa: E402
from run_budget import draws, M, NPLAN, NSCORE, BUDGETS  # noqa: E402
from common import make_draws, live_edges, cascade_sizes, greedy  # noqa: E402
from vmodel import village, kappa  # noqa: E402
from run3 import all_villages, DELTA, KMAX, NCAND, R_PLAN, R_EVAL  # noqa: E402

OUT = os.path.join(HERE, "results", "m4_fill")
M4_OUT = m4.OUT
RS, R_FD = [1.0, 1.2], 1.0
COLLAPSE = 0.25
# (share, arm) -> parts scored
UNITS = [(0.20, "M4-MAP"), (0.20, "M4-plug"), (0.10, "M4-NUTS"), (0.10, "M4-MAP"), (0.05, "M4-NUTS"), (0.05, "M4-MAP")]
st = lambda s: f"{int(round(100 * s))}"
SI = lambda s: SHARES.index(s)                     # survey-share's world-seed index: 5% -> 1, 10% -> 2, 20% -> 3


def nuts_path(share, rep):
    return os.path.join(M4_OUT, f"fit_full_rep{rep}.npz") if share == 0.20 else os.path.join(OUT, f"fit_s{st(share)}_rep{rep}.npz")


# ---------------- fits ----------------
def fit_nuts(share, rep):
    """m4.run_fit at another share (identical code path; output to results/m4_fill)."""
    vs = all_villages()
    d = data([SSurvey(v, rep, share) for v in vs], "full")
    s, info = run_nuts(d, "full", seed=rep)
    dg = diagnostics(s)
    flat = {k: v.reshape(-1, *v.shape[2:]) for k, v in s.items()}
    idx = np.linspace(0, len(flat["mu"]) - 1, M).astype(int)
    save = dict(villages=np.array(vs))
    for k, v in flat.items():
        if k in ("u_th", "eps_B"):
            continue
        save[k] = v[idx]
        save[k + "_all"] = v if v.ndim <= 2 and v.size <= 5e5 else v[idx]
    save["Bv_free"] = (flat["Bfree"][:, None, :] + flat["tau_B"][:, None, None] * flat["eps_B"])[idx]
    save["theta"] = (flat["sigma_th"][:, None] * flat["u_th"])[idx]
    save["off"] = d["off"]
    # posterior means of the non-centred coordinates, for the MAP start
    save["eps_B_mean"] = flat["eps_B"].mean(0); save["u_th_mean"] = flat["u_th"].mean(0)
    np.savez_compressed(nuts_path(share, rep), **save)
    q = lambda x: dict(median=float(np.median(x)), q10=float(np.quantile(x, 0.1)), q90=float(np.quantile(x, 0.9)))
    js = dict(rep=rep, share=share, nuts=info, diag=dg, n_terms=int(len(d["Y"])), tau_B=q(flat["tau_B"]), sigma_th=q(flat["sigma_th"]))
    json.dump(js, open(nuts_path(share, rep).replace(".npz", ".json"), "w"), indent=1)
    print(json.dumps({k: js[k] for k in ("nuts", "diag", "n_terms")}, indent=1), flush=True)     # tau / sigma not printed


def nuts_means(share, rep, V, NT):
    """Start at the NUTS posterior means (non-centred coordinates). For the 20% fit (m4.run_fit) eps_B / u_th were not saved:
    recover them from the thinned draws, eps = mean((Bv - Bfree)/tau), u = mean(theta/sigma)."""
    z = np.load(nuts_path(share, rep))
    tau, sig = z["tau_B"], z["sigma_th"]
    eps = z["eps_B_mean"] if "eps_B_mean" in z.files else ((z["Bv_free"] - z["Bfree"][:, None, :]) / tau[:, None, None]).mean(0)
    u = z["u_th_mean"] if "u_th_mean" in z.files else (z["theta"] / sig[:, None]).mean(0)
    return dict(mu=float(z["mu"].mean()), alpha=z["alpha"].mean(0), beta=z["beta"].mean(0), Bfree=z["Bfree"].mean(0),
                tau_B=float(tau.mean()), eps_B=eps.reshape(V, NF), sigma_th=float(sig.mean()), u_th=u.reshape(NT))


def fit_map(share, rep):
    jax = _jax()
    import jax.numpy as jnp
    from numpyro.infer.util import log_density
    from scipy.optimize import minimize
    vs = all_villages()
    d = data([SSurvey(v, rep, share) for v in vs], "full")
    V, NT = d["V"], d["NT"]
    model = model_fn(d, "full")
    sizes = [("mu", 1), ("alpha", V), ("beta", 5), ("Bfree", NF), ("log_tau", 1), ("eps_B", V * NF), ("log_sig", 1), ("u_th", NT)]
    cut = np.cumsum([0] + [s for _, s in sizes])

    def unpack(w):
        p = {k: w[cut[i]:cut[i + 1]] for i, (k, _) in enumerate(sizes)}
        return dict(mu=p["mu"][0], alpha=p["alpha"], beta=p["beta"], Bfree=p["Bfree"], tau_B=jnp.exp(p["log_tau"][0]),
                    eps_B=p["eps_B"].reshape(V, NF), sigma_th=jnp.exp(p["log_sig"][0]), u_th=p["u_th"])

    def pack(q):
        return np.r_[q["mu"], q["alpha"], q["beta"], q["Bfree"], np.log(q["tau_B"]), np.ravel(q["eps_B"]), np.log(q["sigma_th"]), q["u_th"]]

    f = jax.jit(jax.value_and_grad(lambda w: -log_density(model, (), {}, unpack(w))[0]))
    default = dict(mu=-2.3, alpha=np.full(V, -2.3), beta=np.zeros(5), Bfree=np.zeros(NF), tau_B=0.5, eps_B=np.zeros((V, NF)),
                   sigma_th=0.5, u_th=np.zeros(NT))
    w_def = pack(default)
    starts = [("nuts_means", pack(nuts_means(share, rep, V, NT))), ("default", w_def),
              ("jitter", w_def + 0.3 * np.random.default_rng([rep, int(100 * share), 2100]).normal(size=len(w_def)))]
    res = []
    for name, w0 in starts:
        t = time.time()
        r = minimize(lambda w: tuple(np.asarray(x, float) for x in f(jnp.asarray(w))), w0, jac=True, method="L-BFGS-B",
                     options=dict(maxiter=20000, maxfun=10 ** 6, ftol=1e-12, gtol=1e-6))
        q = {k: np.asarray(v) for k, v in unpack(r.x).items()}
        res.append((name, q, dict(start=name, fun=float(r.fun), success=bool(r.success), nit=int(r.nit), nfev=int(r.nfev), message=str(r.message), sec=time.time() - t,
                                  tau_B=float(q["tau_B"]), sigma_th=float(q["sigma_th"]))))
    best = min(res, key=lambda x: x[2]["fun"])
    q = best[1]
    js = json.load(open(nuts_path(share, rep).replace(".npz", ".json")))
    flags = dict(tau_B_collapsed=bool(q["tau_B"] < COLLAPSE * js["tau_B"]["median"]),
                 sigma_th_collapsed=bool(q["sigma_th"] < COLLAPSE * js["sigma_th"]["median"]))
    np.savez_compressed(os.path.join(OUT, f"map_s{st(share)}_rep{rep}.npz"), villages=np.array(vs), alpha=q["alpha"], beta=q["beta"],
                        Bfree=q["Bfree"], tau_B=q["tau_B"], sigma_th=q["sigma_th"], mu=q["mu"],
                        Bv_free=q["Bfree"][None, :] + q["tau_B"] * q["eps_B"], theta=q["sigma_th"] * q["u_th"], off=d["off"])
    out = dict(share=share, rep=rep, best=best[0], starts=[x[2] for x in res], fun_spread=float(max(x[2]["fun"] for x in res) - best[2]["fun"]),
               best_tau_B=float(q["tau_B"]), best_sigma_th=float(q["sigma_th"]), nuts_tau_B_median=js["tau_B"]["median"], nuts_sigma_th_median=js["sigma_th"]["median"], collapse=flags)
    json.dump(out, open(os.path.join(OUT, f"map_s{st(share)}_rep{rep}.json"), "w"), indent=1)
    # printed: convergence and objective spread only (tau / sigma values and collapse flags are diagnostics of the fit, not scores;
    # they are left in the json and listed as seen in the prereg if opened)
    print(json.dumps(dict(share=share, rep=rep, best=best[0], fun_spread=out["fun_spread"],
                          starts=[dict(start=x[2]["start"], success=x[2]["success"], nit=x[2]["nit"], sec=round(x[2]["sec"], 1)) for x in res])), flush=True)


# ---------------- point-estimate worlds ----------------
def point_z(share, rep, arm):
    """M copies of one parameter set, in m4_worlds' layout."""
    if arm == "M4-MAP":
        z = np.load(os.path.join(OUT, f"map_s{st(share)}_rep{rep}.npz"))
        a, b, Bv, th = z["alpha"], z["beta"], z["Bv_free"], z["theta"]
    else:                                                     # M4-plug: posterior means over the 100 thinned NUTS draws
        z = np.load(nuts_path(share, rep))
        a, b, Bv, th = z["alpha"].mean(0), z["beta"].mean(0), z["Bv_free"].mean(0), z["theta"].mean(0)
    rep_ = lambda x: np.repeat(np.asarray(x)[None], M, axis=0)
    return dict(villages=z["villages"], alpha=rep_(a), beta=rep_(b), Bv_free=rep_(Bv), theta=rep_(th), off=z["off"])


def load_z(share, rep, arm):
    if arm == "M4-NUTS":
        z = np.load(nuts_path(share, rep))
        return {k: z[k] for k in ("villages", "alpha", "beta", "Bv_free", "theta", "off")}
    return point_z(share, rep, arm)


# ---------------- scoring: copies of m4.job's two paths ----------------
def fd_path(S, W, Ek, v, rep):
    A, n = S.A, S.n
    p = R_FD / (kappa(A) - 1)
    ns = max(2, int(round(0.03 * n))); kmax = int(np.ceil(0.15 * n)); ncand = max(40, 2 * kmax); thr = 0.25 * n
    Ks = [int(np.ceil(b * n)) for b in BUDGETS]
    Up, Sp = draws(n, NPLAN, ns, np.random.default_rng([v, rep, int(10 * R_FD), 1]))
    Us, Ss = draws(n, NSCORE, ns, np.random.default_rng([v, rep, int(10 * R_FD), 2]))
    LEt = live_edges(A[None].astype(float), Us, p)
    sc = lambda St: float(cascade_sizes(LEt, Ss, n, St).mean())
    order = lambda W_, Ek_: [int(i) for i in greedy(live_edges(W_, Up, p), Sp, n, [int(i) for i in np.argsort(-Ek_)[:ncand]], kmax, thr, "mean")[-1]]
    o = order(W, Ek)
    return dict(order=o, scores={str(K): sc(o[:K]) for K in Ks}, Ks=Ks, empty=sc([])), order


def safety_path(S, W, v, rep, Rs=RS):
    A, n = S.A, S.n
    cands = [int(i) for i in np.argsort(-np.where(S.O, A, 0).sum(1))[:NCAND]]
    out = {}
    for R in Rs:
        p = R / (kappa(A) - 1); thr = 0.25 * n
        Up3, Sp3 = make_draws(n, R_PLAN, np.random.default_rng([v, rep, int(10 * R), 1, 0, 20]))
        Ue, Se = make_draws(n, R_EVAL, np.random.default_rng([v, rep, int(10 * R), 2, 0, 20]))
        LEt3 = live_edges(A[None].astype(float), Ue, p)
        bad = lambda LE, St, rem: float(np.mean(cascade_sizes(LE, St, n, rem) > thr))
        LEp, LEe = live_edges(W, Up3, p), live_edges(W, Ue, p)
        sets = greedy(LEp, Sp3, n, cands, KMAX, thr, "bad")
        own = [bad(LEe, Se, s) for s in sets]; tru = [bad(LEt3, Se, s) for s in sets]
        ok = [i for i, x in enumerate(own) if x <= DELTA]; ki = ok[0] if ok else KMAX - 1
        out[str(R)] = dict(order=[int(x) for x in sets[-1]], own=own, truth=tru, k=ki + 1, feasible=bool(ok),
                           own_bad=own[ki], truth_bad=tru[ki], own_none=bad(LEe, Se, []))
    return out


_SS, _M4J = {}, {}


def ssjob(v, rep):
    if not _SS:
        for r in map(json.loads, open(os.path.join(SS_OUT, "jobs.jsonl"))):
            _SS[(r["v"], r["rep"])] = dict(empty=r["empty"], seen=r["seen"],
                                           arms={s: {a: r["arms"][s][a] for a in ("NUTS-pooled", "MAP-pooled")} for s in ("5", "10", "20")})
    return _SS[(v, rep)]


def m4job(v, rep):
    if not _M4J:
        for r in map(json.loads, open(os.path.join(M4_OUT, "jobs_full.jsonl"))):
            _M4J[(r["v"], r["rep"])] = dict(fd_order=r["fd"]["order"], safety={R: x["order"] for R, x in r["safety"].items()})
    return _M4J[(v, rep)]


def job(args):
    v, rep, share, arm = args[:4]
    pilot = len(args) > 4 and args[4]
    t0 = time.time()
    S = SSurvey(v, rep, share)
    z = load_z(share, rep, arm)
    j = list(z["villages"]).index(v)
    res = dict(v=v, rep=rep, share=share, arm=arm, n=S.n, fd={}, safety={}, gate={}, sec={})
    W, Ek, _ = m4_worlds(S, z, j, "full", np.random.default_rng([v, rep, 13, SI(share)]))
    t = time.time()
    res["fd"], order = fd_path(S, W, Ek, v, rep)
    res["sec"]["fd"] = time.time() - t
    if share == 0.20:
        t = time.time()
        res["safety"] = safety_path(S, W, v, rep)
        res["sec"]["safety"] = time.time() - t
    ss = ssjob(v, rep)
    res["gate"]["empty_equals_survey_share"] = abs(res["fd"]["empty"] - ss["empty"]["mean"]) < 1e-12
    res["gate"]["seen_equals_survey_share"] = [int(i) for i in np.flatnonzero(S.seen)] == ss["seen"][st(share)]
    if pilot:
        if share == 0.20 and arm == "M4-MAP":
            # this file's copies of m4.job's paths, given M4-NUTS draws, reproduce Run 3's M4 fixed-dose order and R = 1.0 safety order
            zn = load_z(share, rep, "M4-NUTS")
            Wn, Ekn, _ = m4_worlds(S, zn, j, "full", np.random.default_rng([v, rep, 13, SI(share)]))
            res["gate"]["fd_reproduces_run3_M4"] = order(Wn, Ekn) == m4job(v, rep)["fd_order"]
            res["gate"]["safety_R1_reproduces_run3_M4"] = safety_path(S, Wn, v, rep, Rs=[1.0])["1.0"]["order"] == m4job(v, rep)["safety"]["1.0"]
        if share < 0.20 and arm == "M4-NUTS":
            # M3-NUTS through the same worlds / greedy reproduces survey-share's NUTS-pooled order at this share
            from survey_share import pars_for
            from run_budget import worlds
            zs = np.load(os.path.join(SS_OUT, f"fits_rep{rep}.npz"))
            js = list(zs["villages"]).index(v)
            W3, Ek3 = worlds(S, pars_for(zs, f"p{st(share)}", "nuts", js), np.random.default_rng([v, rep, 13, SI(share)]))
            res["gate"]["m3_nuts_reproduces_ss"] = order(W3, Ek3) == ss["arms"][st(share)]["NUTS-pooled"]["order"]
    res["t"] = time.time() - t0
    if pilot:
        res["fd"], res["safety"] = {}, {}
    print(f"v{v} rep{rep} s{st(share)} {arm} n{S.n} {res['t']:.0f}s " + (json.dumps(res["gate"]) if pilot else ""), flush=True)
    return res


# ---------------- summary ----------------
def summary():
    from summ_budget import vboot
    rows = [json.loads(l) for l in open(os.path.join(OUT, "jobs.jsonl"))]
    R4 = {(r["v"], r["rep"], r["share"], r["arm"]): r for r in rows}
    ssj = {(r["v"], r["rep"]): r for r in map(json.loads, open(os.path.join(SS_OUT, "jobs.jsonl")))}
    m4j = {(r["v"], r["rep"]): r for r in map(json.loads, open(os.path.join(M4_OUT, "jobs_full.jsonl")))}
    s1 = {(r["v"], r["rep"], r["R"]): r for r in map(json.loads, open(os.path.join(HERE, "results", "safety_m3", "jobs.jsonl")))}
    keys = sorted(ssj)
    base = [dict(v=v, rep=rep) for v, rep in keys]
    out = dict(n_rows=len(rows), regret={}, diff={}, unsafe={}, k={}, infeasible={}, fits={}, maps={})
    out["gate_failures"] = {}
    for x in rows:
        for g, ok in x["gate"].items():
            out["gate_failures"][g] = out["gate_failures"].get(g, 0) + int(not ok)

    def L(v, rep, share, arm, K):
        s = ssj[(v, rep)]
        if arm == "M3-NUTS":
            return s["arms"][st(share)]["NUTS-pooled"]["scores"][K]["mean"]
        if arm == "M3-MAP":
            return s["arms"][st(share)]["MAP-pooled"]["scores"][K]["mean"]
        if arm == "M4-NUTS" and share == 0.20:
            return m4j[(v, rep)]["fd"]["scores"][K]
        r = R4.get((v, rep, share, arm))
        return None if r is None else r["fd"]["scores"][K]

    def reg(x, share, arm, bi):
        s = ssj[(x["v"], x["rep"])]
        K = str(s["Ks"][bi]); lo = s["arms"]["oracle"]["scores"][K]["mean"]; L0 = s["empty"]["mean"]
        l = L(x["v"], x["rep"], share, arm, K)
        return None if (l is None or L0 - lo <= 0) else (l - lo) / (L0 - lo)
    sub = lambda a, b: None if a is None or b is None else a - b
    mci = lambda rs, f: (lambda vals: dict(mean=float(np.mean(vals)), se=vboot(rs, f), n=len(vals)) if vals else None)([y for y in map(f, rs) if y is not None])
    for share in (0.05, 0.10, 0.20):
        arms = ["M4-NUTS", "M4-MAP", "M3-NUTS", "M3-MAP"] + (["M4-plug"] if share == 0.20 else [])
        for bi, b in ((0, 5), (1, 10)):
            for a in arms:
                out["regret"][f"s{st(share)}|b{b}|{a}"] = mci(base, lambda x, a=a, bi=bi, share=share: reg(x, share, a, bi))
            for a, c in (("M4-MAP", "M4-NUTS"), ("M4-NUTS", "M3-NUTS"), ("M4-MAP", "M3-MAP"), ("M4-plug", "M4-NUTS")):
                if a in arms:
                    out["diff"][f"s{st(share)}|b{b}|{a}-{c}"] = mci(base, lambda x, a=a, c=c, bi=bi, share=share: sub(reg(x, share, a, bi), reg(x, share, c, bi)))
    # safety, 20%: matched rows
    un = lambda d: float(d["truth_bad"] > 0.12)
    srows = []
    for (v, rep) in keys:
        for R in ("1.0", "1.2"):
            row = dict(v=v, rep=rep, R=R, a={"M4-NUTS": m4j[(v, rep)]["safety"][R], "M3-MAP": s1[(v, rep, float(R))]["arm"]["M3-MAP"],
                                             "M3-NUTS": s1[(v, rep, float(R))]["arm"]["M3-NUTS"]})
            for a in ("M4-MAP", "M4-plug"):
                r = R4.get((v, rep, 0.20, a))
                row["a"][a] = None if r is None else r["safety"][R]
            srows.append(row)
    SA = ["M4-NUTS", "M4-MAP", "M4-plug", "M3-NUTS", "M3-MAP"]
    g = lambda r, a, f: None if r["a"][a] is None else f(r["a"][a])
    for lab, sel in (("pooled", None), ("R1.0", "1.0"), ("R1.2", "1.2")):
        rs = [r for r in srows if sel is None or r["R"] == sel]
        for a in SA:
            out["unsafe"][f"{lab}|{a}"] = mci(rs, lambda r, a=a: g(r, a, un))
            out["k"][f"{lab}|{a}"] = mci(rs, lambda r, a=a: g(r, a, lambda d: d["k"]))
            out["infeasible"][f"{lab}|{a}"] = mci(rs, lambda r, a=a: g(r, a, lambda d: float(not d["feasible"])))
        for a, c in (("M3-MAP", "M4-MAP"), ("M4-MAP", "M4-NUTS"), ("M4-plug", "M4-NUTS"), ("M3-MAP", "M4-plug")):
            out["diff"][f"{lab}|unsafe|{a}-{c}"] = mci(rs, lambda r, a=a, c=c: sub(g(r, a, un), g(r, c, un)))
    for share in (0.05, 0.10):
        for rep in (0, 1):
            p = nuts_path(share, rep).replace(".npz", ".json")
            if os.path.exists(p):
                out["fits"][f"s{st(share)}_rep{rep}"] = json.load(open(p))
    for share in (0.05, 0.10, 0.20):
        for rep in (0, 1):
            p = os.path.join(OUT, f"map_s{st(share)}_rep{rep}.json")
            if os.path.exists(p):
                out["maps"][f"s{st(share)}_rep{rep}"] = json.load(open(p))
    V = {}
    d = out["diff"]["s20|b10|M4-MAP-M4-NUTS"]; V["F1"] = dict(diff=d, holds=bool(abs(d["mean"]) <= 0.01))
    d = out["diff"]["pooled|unsafe|M3-MAP-M4-MAP"]; V["F2"] = dict(diff=d, holds=bool(d["mean"] > 2 * d["se"]))
    d = out["diff"]["pooled|unsafe|M4-MAP-M4-NUTS"]; V["F3"] = dict(diff=d, holds=bool(abs(d["mean"]) < 2 * d["se"]))
    gain = lambda x, s: sub(reg(x, s, "M3-NUTS", 1), reg(x, s, "M4-NUTS", 1))
    d = mci(base, lambda x: sub(gain(x, 0.10), gain(x, 0.20)))
    V["F4"] = dict(gain10=mci(base, lambda x: gain(x, 0.10)), gain20=mci(base, lambda x: gain(x, 0.20)), diff=d, holds=bool(d["mean"] >= 0))
    V["F5"] = dict(gain5=mci(base, lambda x: gain(x, 0.05)), note="exploratory, no verdict")
    out["predictions"] = V
    out["verdicts"] = {k: ("SUPPORTED" if x["holds"] else "NOT SUPPORTED") for k, x in V.items() if "holds" in x}
    # POST-HOC (added 2026-12-15 after the prereg, at the thinking chat's request, because the M4-MAP joint mode is
    # degenerate: tau_B and sigma_th blow up under the non-centred parameterisation). Same rules as F1-F3, with M4-plug
    # (posterior means) in place of M4-MAP. The preregistered verdicts above are unchanged.
    P = {}
    d = out["diff"]["s20|b10|M4-plug-M4-NUTS"]; P["F1"] = dict(diff=d, holds=bool(abs(d["mean"]) <= 0.01))
    d = out["diff"]["pooled|unsafe|M3-MAP-M4-plug"]; P["F2"] = dict(diff=d, holds=bool(d["mean"] > 2 * d["se"]))
    d = out["diff"]["pooled|unsafe|M4-plug-M4-NUTS"]; P["F3"] = dict(diff=d, holds=bool(abs(d["mean"]) < 2 * d["se"]))
    out["posthoc_plug"] = dict(predictions=P, verdicts={k: ("SUPPORTED" if x["holds"] else "NOT SUPPORTED") for k, x in P.items()})
    sc = {}
    for share in (0.05, 0.10, 0.20):
        for rep in (0, 1):
            z = np.load(os.path.join(OUT, f"map_s{st(share)}_rep{rep}.npz")); n = np.load(nuts_path(share, rep))
            th_n = n["theta"]; bv_n = n["Bv_free"]
            sc[f"s{st(share)}_rep{rep}"] = dict(map_tau_B=float(z["tau_B"]), map_sigma_th=float(z["sigma_th"]), map_theta_sd=float(np.std(z["theta"])),
                                               map_Bv_free_sd=float(np.std(z["Bv_free"])), nuts_tau_B_median=float(np.median(n["tau_B"])),
                                               nuts_sigma_th_median=float(np.median(n["sigma_th"])), nuts_theta_sd=float(np.mean(np.std(th_n, axis=1))),
                                               plug_theta_sd=float(np.std(th_n.mean(0))), nuts_Bv_free_sd=float(np.mean([np.std(b) for b in bv_n])),
                                               plug_Bv_free_sd=float(np.std(bv_n.mean(0))))
    out["map_scales"] = sc
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    L_ = [f"{k}: {x['mean']:.3f} ({x['se']:.3f}) n{x['n']}" for blk in ("regret", "diff", "unsafe", "k", "infeasible") for k, x in out[blk].items() if x]
    print("\n".join(L_)); print(out["verdicts"], out["gate_failures"])


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    c = sys.argv[1]
    if c == "fit":
        fit_nuts(float(sys.argv[2]), int(sys.argv[3]))
    elif c == "map":
        fit_map(float(sys.argv[2]), int(sys.argv[3]))
    elif c == "summary":
        summary()
    elif c in ("jobs", "pilot"):
        w = int(sys.argv[2]) if len(sys.argv) > 2 else 8
        if c == "pilot":
            pp = os.path.join(OUT, "pilot.jsonl"); jobs = [(v, 0, s, a, True) for v in pilot_villages() for s, a in UNITS]
        else:
            pp = os.path.join(OUT, "jobs.jsonl")
            done = {(r["v"], r["rep"], r["share"], r["arm"]) for r in map(json.loads, open(pp))} if os.path.exists(pp) else set()
            jobs = [(v, rep, s, a) for rep in (0, 1) for v in all_villages() for s, a in UNITS if (v, rep, s, a) not in done]
        jobs.sort(key=lambda x: -len(village(x[0])[0]) * (3 if x[2] == 0.20 else 1))
        with get_context("fork").Pool(w) as pool:
            for r in pool.imap_unordered(job, jobs):
                with open(pp, "a") as fh:
                    fh.write(json.dumps(r) + "\n")
