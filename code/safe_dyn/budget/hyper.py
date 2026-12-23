"""Run 4 of ideas/spec-overnight-2026-12-15.md (as amended: leave-one-village-out primary): M3 hyperparameters without the truth.
Model: M3 with alpha_v ~ N(mu, s_a^2), beta ~ N(0, s_b^2), Bfree ~ N(0, s_B^2); mu ~ N(0, 1). MAP-pooled fits, random surveys only.
Held-out scores use survey data only (never the true network):
  primary   LOVO: 10 folds of villages; in a fold village keep a random half of its interviewees [v, rep, 2091] and score the
            log-likelihood of the other half's reported rows (pairs with >= 1 held-out interviewee and no kept interviewee);
            all other villages keep their full survey.
  secondary held-out interviewees: 20% of every village's interviewees [v, rep, 2092] held out at once, same scoring.
Grid: one at a time over {0.5, 1, 2} around (1, 1, 1), then the best combination; chosen per survey share (10%, 20%) by
LOVO log-likelihood summed over reps 0, 1 and folds.
PPCs (survey data only): replicate the interviewees' reported ties under M3-NUTS (survey-share p20) and M4 draws.
Decision check: refit MAP-pooled at the chosen values, rescore survey-share's fixed-dose MAP-pooled arm (10% budget).
LOVO = leave-half-the-interviewees-out in one fold of villages (~7) at a time: the conservative reading of "the held-out village's
partial survey" that keeps tuning on survey data; hold-out seeds [v, rep, 2091 | 2092, 100 s].
python hyper.py grid [workers] | best [workers] | chosen | ppc | refit | jobs [workers] | summary"""
import os, sys, json, time
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")
from multiprocessing import get_context
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from m3 import FREE, PAIRS, Bfull, _jax, stacked  # noqa: E402
from survey_share import SSurvey, pars_for, OUT as SS_OUT  # noqa: E402
from run_budget import worlds, draws, M, NPLAN, NSCORE, BUDGETS  # noqa: E402
from common import live_edges, cascade_sizes, greedy  # noqa: E402
from vmodel import village, kappa  # noqa: E402
from run3 import all_villages  # noqa: E402

OUT = os.path.join(HERE, "results", "hyper")
M4_OUT = os.path.join(HERE, "results", "m4")
SHARES, REPS, NFOLD = [0.10, 0.20], [0, 1], 10
VALS = [0.5, 1.0, 2.0]
ONE_AT_A_TIME = [(a, 1.0, 1.0) for a in VALS] + [(1.0, b, 1.0) for b in VALS if b != 1.0] + [(1.0, 1.0, c) for c in VALS if c != 1.0]


def map_fit(svs, h):
    jax = _jax()
    import jax.numpy as jnp
    from scipy.optimize import minimize
    sa, sb, sB = h
    vi, TX, Tc, TN, TY = (jnp.asarray(x) for x in stacked(svs))
    V = len(svs); free = jnp.array(FREE)

    def nlp(w):
        alpha, mu, beta, bf = w[:V], w[V], w[V + 1:V + 6], w[V + 6:]
        B = jnp.zeros(len(PAIRS)).at[free].set(bf)
        lam = jnp.exp(alpha[vi] + TX @ beta + B[Tc])
        ll = jnp.sum(TY * jnp.log(-jnp.expm1(-lam)) - (TN - TY) * lam)
        lp = -0.5 * jnp.sum((alpha - mu) ** 2) / sa ** 2 - 0.5 * mu ** 2 - 0.5 * jnp.sum(beta ** 2) / sb ** 2 - 0.5 * jnp.sum(bf ** 2) / sB ** 2
        return -(ll + lp)
    f = jax.jit(jax.value_and_grad(nlp))
    w0 = np.r_[np.full(V, -2.3), -2.3, np.zeros(5), np.zeros(len(FREE))]
    r = minimize(lambda w: tuple(np.asarray(t, float) for t in f(jnp.asarray(w))), w0, jac=True, method="L-BFGS-B",
                 options=dict(maxiter=20000, maxfun=20000))
    w = r.x
    return dict(alpha=w[:V], mu=w[V], beta=w[V + 1:V + 6], Bfree=w[V + 6:]), dict(success=bool(r.success), nit=int(r.nit))


def holdout(S, frac, seed):
    """Split interviewees: kept, held. Score pairs = >= 1 held endpoint, no kept endpoint (revealed only by the held rows)."""
    ints = np.flatnonzero(S.seen)
    rng = np.random.default_rng(seed)
    nh = int(np.ceil(frac * len(ints) - 1e-9)) if frac < 1 else len(ints)
    held = set(int(x) for x in rng.permutation(ints)[:nh])
    kept = [int(i) for i in ints if int(i) not in held]
    return kept, sorted(held)


def score_pairs(S, kept, held):
    i, j = S.iu
    K = np.zeros(S.n, bool); K[kept] = True
    H = np.zeros(S.n, bool); H[held] = True
    m = (H[i] | H[j]) & ~K[i] & ~K[j]
    return m


def ll_pairs(S, mask, fit, jv):
    B = Bfull(fit["Bfree"])
    eta = fit["alpha"][jv] + S.Xp[mask] @ fit["beta"] + B[S.cp[mask]]
    lam = np.exp(eta); y = S.A[S.iu][mask]
    return float(np.sum(y * np.log(-np.expm1(-lam)) - (1 - y) * lam))


def folds(vs, rep):
    rng = np.random.default_rng([rep, 2090]); perm = rng.permutation(len(vs))
    return {vs[k]: int(f) for f, ks in enumerate(np.array_split(perm, NFOLD)) for k in ks}


def grid_task(args):
    scheme, s, rep, h, fold = args
    t = time.time()
    vs = all_villages()
    base = {v: SSurvey(v, rep, s) for v in vs}
    svs, score = [], []
    F = folds(vs, rep)
    for jv, v in enumerate(vs):
        S = base[v]
        if scheme == "lovo" and F[v] == fold:
            kept, held = holdout(S, 0.5, [v, rep, 2091, int(100 * s)])
        elif scheme == "heldint":
            kept, held = holdout(S, 0.2, [v, rep, 2092, int(100 * s)])
        else:
            svs.append(S); continue
        Sk = SSurvey(v, rep, None, seen=kept)
        svs.append(Sk); score.append((jv, S, score_pairs(S, kept, held)))
    fit, info = map_fit(svs, h)
    ll = sum(ll_pairs(S, m, fit, jv) for jv, S, m in score)
    return dict(scheme=scheme, s=s, rep=rep, h=list(h), fold=fold, ll=ll, n_pairs=int(sum(m.sum() for _, _, m in score)),
                info=info, sec=time.time() - t)


def run_grid(workers, combos=None):
    os.makedirs(OUT, exist_ok=True)
    pp = os.path.join(OUT, "grid.jsonl")
    done = {(r["scheme"], r["s"], r["rep"], tuple(r["h"]), r["fold"]) for r in map(json.loads, open(pp))} if os.path.exists(pp) else set()
    H = combos or ONE_AT_A_TIME
    tasks = [("lovo", s, rep, h, f) for s in SHARES for rep in REPS for h in H for f in range(NFOLD)]
    tasks += [("heldint", s, rep, h, -1) for s in SHARES for rep in REPS for h in H]
    tasks = [t for t in tasks if (t[0], t[1], t[2], tuple(t[3]), t[4]) not in done]
    print(f"{len(tasks)} grid tasks", flush=True)
    with get_context("spawn").Pool(workers) as P:
        for r in P.imap_unordered(grid_task, tasks):
            with open(pp, "a") as fh:
                fh.write(json.dumps(r) + "\n")


def choose(rows, scheme, s):
    tot = {}
    for r in rows:
        if r["scheme"] == scheme and r["s"] == s:
            tot.setdefault(tuple(r["h"]), []).append(r["ll"] if r["info"]["success"] else None)
    need = NFOLD * len(REPS) if scheme == "lovo" else len(REPS)
    tot = {h: sum(x) for h, x in tot.items() if len(x) == need and None not in x}
    assert all(h in tot for h in ONE_AT_A_TIME), ("incomplete or non-converged grid", scheme, s)
    one = {h: v for h, v in tot.items() if h in ONE_AT_A_TIME}
    best = tuple(max(VALS, key=lambda x: one.get(tuple(x if q == k else 1.0 for q in range(3)), -np.inf)) for k in range(3))
    return best, tot


def run_best(workers):
    rows = [json.loads(l) for l in open(os.path.join(OUT, "grid.jsonl"))]
    combos = sorted({choose(rows, "lovo", s)[0] for s in SHARES} - set(ONE_AT_A_TIME))
    print("best-combination grid points to add:", combos, flush=True)        # values chosen are printed; log-liks are not
    if combos:
        run_grid(workers, combos)


def chosen():
    rows = [json.loads(l) for l in open(os.path.join(OUT, "grid.jsonl"))]
    out = {}
    for s in SHARES:
        best, tot = choose(rows, "lovo", s)
        final = max([best, (1.0, 1.0, 1.0)] + [h for h in ONE_AT_A_TIME], key=lambda h: tot.get(h, -np.inf))
        out[str(s)] = dict(best_one_at_a_time=best, chosen=final)
        sb, _ = choose(rows, "heldint", s); out[str(s)]["heldint_best_one_at_a_time"] = sb
    return out


# ---------------- PPCs (survey data only) ----------------
def stats_rep(S, P, rng):
    """Replicate the observed pairs (pairs with an interviewee) from tie probabilities P (per pair, upper triangle)."""
    y = np.zeros(len(P)); y[S.sp] = rng.random(S.sp.sum()) < P[S.sp]
    return stats_obs(S, y)


def stats_obs(S, y):
    n = S.n; W = np.zeros((n, n)); W[S.iu] = y; W = W + W.T
    d = W[S.seen].sum(1)
    ci, cj = S.c[S.iu[0]], S.c[S.iu[1]]
    same = float(np.sum(y[S.sp] * (ci == cj)[S.sp]))
    tri = float(np.trace(W @ W @ W) / 6)
    ties = float(y[S.sp].sum())
    return np.array([d.mean(), d.std(), d.max(), same / max(ties, 1.0), ties, tri])


def ppc(rep):
    vs = all_villages(); zs = np.load(os.path.join(SS_OUT, f"fits_rep{rep}.npz"))
    z4p = os.path.join(M4_OUT, f"fit_full_rep{rep}.npz")
    z4 = np.load(z4p) if os.path.exists(z4p) else None
    names = ["deg_mean", "deg_sd", "deg_max", "within_caste_share", "ties", "triangles"]
    obs = np.zeros(6); rep3 = np.zeros((M, 6)); rep4 = np.zeros((M, 6)); rep4n = np.zeros((M, 6))
    if z4 is not None:
        z4 = {q: z4[q] for q in ("alpha", "beta", "Bv_free", "theta", "off", "sigma_th")}
    for j, v in enumerate(vs):
        S = SSurvey(v, rep, 0.20)
        y = S.A[S.iu].astype(float) * S.sp
        so = stats_obs(S, y); obs += agg(so)
        rng = np.random.default_rng([v, rep, 2093])
        rng_new = np.random.default_rng([v, rep, 2094])
        for m, (al, be, B) in enumerate(pars_for(zs, "p20", "nuts", j)):
            rep3[m] += agg(stats_rep(S, -np.expm1(-np.exp(S.eta_pairs(al, be, B))), rng))
        if z4 is not None:
            i, k = S.iu; o = int(z4["off"][j])
            for m in range(M):
                th = z4["theta"][m, o:o + S.n]
                eta = float(z4["alpha"][m, j]) + S.Xp @ z4["beta"][m] + Bfull(z4["Bv_free"][m, j])[S.cp] + th[i] + th[k]
                rep4[m] += agg(stats_rep(S, -np.expm1(-np.exp(eta)), rng))
                # theta redrawn from N(0, sigma_th^2): a new-household check, not conditioned on the interviewees' own rows
                thn = z4["sigma_th"][m] * rng_new.normal(size=S.n)
                eta_n = eta - th[i] - th[k] + thn[i] + thn[k]
                rep4n[m] += agg(stats_rep(S, -np.expm1(-np.exp(eta_n)), rng_new))
    # village-summed statistics: mean and SD of interviewee degree averaged over villages; max = mean over villages of the max
    obs, rep3, rep4, rep4n = obs / len(vs), rep3 / len(vs), rep4 / len(vs), rep4n / len(vs)
    out = dict(rep=rep, stats=names, observed=obs.tolist())
    for nm, R_ in (("M3", rep3), ("M4", rep4 if z4 is not None else None), ("M4_theta_redrawn", rep4n if z4 is not None else None)):
        if R_ is None:
            continue
        out[nm] = dict(rep_mean=R_.mean(0).tolist(), ppp_upper=[float(np.mean(R_[:, q] >= obs[q])) for q in range(6)],
                       ppp_two_sided=[float(min(1.0, 2 * min(np.mean(R_[:, q] >= obs[q]), np.mean(R_[:, q] <= obs[q])))) for q in range(6)],
                       replicates=R_.tolist())
    return out


def agg(s):
    return s


def summary():
    from summ_budget import vboot
    out = dict(chosen=chosen())
    ssj = {(r["v"], r["rep"]): r for r in map(json.loads, open(os.path.join(SS_OUT, "jobs.jsonl")))}
    rows = [json.loads(l) for l in open(os.path.join(OUT, "jobs.jsonl"))] if os.path.exists(os.path.join(OUT, "jobs.jsonl")) else []

    def reg(x, tag, bi):
        K = str(x["Ks"][bi]); s = ssj[(x["v"], x["rep"])]
        lo = s["arms"]["oracle"]["scores"][K]["mean"]; L0 = s["empty"]["mean"]
        return None if L0 - lo <= 0 else (x["cp"][tag]["scores"][K] - lo) / (L0 - lo)
    sub = lambda a, b: None if a is None or b is None else a - b
    mci = lambda f: (lambda vals: dict(mean=float(np.mean(vals)), se=vboot(rows, f), n=len(vals)))([y for y in map(f, rows) if y is not None])
    out["regret"], out["diff"] = {}, {}
    if rows:
        for s in ("s10", "s20"):
            for fk in ("tuned", "base"):
                out["regret"][f"b10|{s}|{fk}"] = mci(lambda x, s=s, fk=fk: reg(x, f"{fk}_{s}", 1))
            out["diff"][f"b10|{s}|tuned-base"] = mci(lambda x, s=s: sub(reg(x, f"tuned_{s}", 1), reg(x, f"base_{s}", 1)))
            out["repro"] = dict(base_order_equals_ss_MAP={s: int(sum(x["cp"][f"base_{s}"]["order"] == ssj[(x["v"], x["rep"])]["arms"][s[1:]]["MAP-pooled"]["order"] for x in rows)) for s in ("s10", "s20")}, n=len(rows))
    pp = os.path.join(OUT, "ppc.json")
    ppc_ = json.load(open(pp)) if os.path.exists(pp) else []
    for r in ppc_:
        for nm in ("M3", "M4", "M4_theta_redrawn"):
            if nm in r:
                r[nm].pop("replicates", None)
    out["ppc"] = ppc_
    V = {}
    sa = {s: out["chosen"][s]["chosen"][0] for s in out["chosen"]}
    V["T1"] = dict(s_alpha=sa, holds=bool(all(x != 1.0 for x in sa.values())), mixed=bool(len({x != 1.0 for x in sa.values()}) > 1))
    if rows:
        d = [out["diff"][f"b10|{s}|tuned-base"]["mean"] for s in ("s10", "s20")]
        V["T2"] = dict(diffs=d, holds=bool(all(abs(x) < 0.01 for x in d)))
    if ppc_:
        q = ppc_[0]["stats"].index("deg_sd")
        m3p = [r["M3"]["ppp_upper"][q] for r in ppc_]; m4p = [r["M4"]["ppp_upper"][q] for r in ppc_ if "M4" in r]
        V["T3"] = dict(M3_ppp_upper=m3p, M4_ppp_upper=m4p, holds=bool(all(x < 0.05 for x in m3p) and m4p and all(x >= 0.05 for x in m4p)))
    out["predictions"] = V
    out["verdicts"] = {k: ("MIXED" if x.get("mixed") else "SUPPORTED" if x["holds"] else "NOT SUPPORTED") for k, x in V.items()}
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("chosen", "verdicts", "regret", "diff")}, indent=1, default=str))


# ---------------- decision check ----------------
def job(args):
    v, rep = args[:2]
    t0 = time.time()
    res = dict(v=v, rep=rep, cp={})
    A, _ = village(v); n = len(A)
    p = 1.0 / (kappa(A) - 1)
    ns = max(2, int(round(0.03 * n))); kmax = int(np.ceil(0.15 * n)); ncand = max(40, 2 * kmax); thr = 0.25 * n
    Ks = [int(np.ceil(b * n)) for b in BUDGETS]
    Up, Sp = draws(n, NPLAN, ns, np.random.default_rng([v, rep, 10, 1]))
    Us, Ss = draws(n, NSCORE, ns, np.random.default_rng([v, rep, 10, 2]))
    LEt = live_edges(A[None].astype(float), Us, p)
    sc = lambda St: float(cascade_sizes(LEt, Ss, n, St).mean())
    z = np.load(os.path.join(OUT, f"refit_rep{rep}.npz"))
    j = list(z["villages"]).index(v)
    for si, s in ((2, 0.10), (3, 0.20)):
        S = SSurvey(v, rep, s)
        for fk in ("tuned", "base"):                      # base = (1, 1, 1) refit with the same optimizer settings
            tag = f"{fk}_s{int(100 * s)}"
            pars = [(float(z[f"{tag}_alpha"][j]), z[f"{tag}_beta"], Bfull(z[f"{tag}_Bfree"]))] * M
            W, Ek = worlds(S, pars, np.random.default_rng([v, rep, 13, si]))
            o = [int(i) for i in greedy(live_edges(W, Up, p), Sp, n, [int(i) for i in np.argsort(-Ek)[:ncand]], kmax, thr, "mean")[-1]]
            res["cp"][tag] = dict(order=o, scores={str(K): sc(o[:K]) for K in Ks})
    res["Ks"] = Ks; res["t"] = time.time() - t0
    print(f"v{v} rep{rep} {res['t']:.0f}s", flush=True)
    return res


def refit():
    ch = chosen()
    vs = all_villages()
    for rep in REPS:
        save = dict(villages=np.array(vs)); info = {}
        for s in SHARES:
            h = tuple(ch[str(s)]["chosen"])
            svs = [SSurvey(v, rep, s) for v in vs]
            fit, inf = map_fit(svs, h)
            for k, x in fit.items():
                save[f"tuned_s{int(100 * s)}_{k}"] = x
            # baseline at (1, 1, 1), same optimizer; reproduction against survey-share's p<s>_map
            ref, rinf = map_fit(svs, (1.0, 1.0, 1.0))
            for k, x in ref.items():
                save[f"base_s{int(100 * s)}_{k}"] = x
            inf = dict(inf, base_success=rinf["success"])
            info[str(s)] = dict(h=h, **inf, repro_max_diff_vs_ss=float(max(np.abs(np.atleast_1d(ref[k]) - np.atleast_1d(np.load(os.path.join(SS_OUT, f"fits_rep{rep}.npz"))[f"p{int(100 * s)}_map_{k}"])).max() for k in ("alpha", "mu", "beta", "Bfree"))))
        np.savez_compressed(os.path.join(OUT, f"refit_rep{rep}.npz"), **save)
        json.dump(info, open(os.path.join(OUT, f"refit_rep{rep}.json"), "w"), indent=1)
        print(rep, info, flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    c = sys.argv[1]
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    if c == "grid":
        run_grid(w)
    elif c == "best":
        run_best(w)
    elif c == "chosen":
        print(json.dumps(chosen(), indent=1))
    elif c == "ppc":
        out = [ppc(rep) for rep in REPS]
        json.dump(out, open(os.path.join(OUT, "ppc.json"), "w"), indent=1)
        print("ppc written (not printed before prereg)")
    elif c == "refit":
        refit()
    elif c == "summary":
        summary()
    elif c == "jobs":
        assert all(os.path.exists(os.path.join(OUT, f"refit_rep{r}.npz")) for r in REPS), "run refit first"
        pp = os.path.join(OUT, "jobs.jsonl")
        done = {(r["v"], r["rep"]) for r in map(json.loads, open(pp))} if os.path.exists(pp) else set()
        jobs = [(v, rep) for rep in REPS for v in all_villages() if (v, rep) not in done]
        jobs.sort(key=lambda x: -len(village(x[0])[0]))
        with get_context("fork").Pool(w) as pool:
            for r in pool.imap_unordered(job, jobs):
                with open(pp, "a") as fh:
                    fh.write(json.dumps(r) + "\n")
