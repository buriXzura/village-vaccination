"""Adaptive interviewing with a pooled MAP refit in rounds (ideas/spec-adaptive-survey-2026-12-07.md).
python adaptive.py rounds <rep> [workers]     4 rules x 6 rounds: selection per village, one joint MAP fit per (rule, round)
                                              -> results/adaptive/fits_rep<rep>.npz/.json (surveys, fits, gate info; no scores)
python adaptive.py pilot                      checkpoint jobs for 3 villages, rep 0 -> pilot.jsonl (gate + seconds only)
python adaptive.py jobs [workers] [reps]      checkpoint jobs, 68 villages x reps -> jobs.jsonl"""
import os, sys, json, time
from multiprocessing import get_context
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "cascade"))
from m3 import FREE, Bfull, model_fn, _jax  # noqa: E402
from run_budget import worlds, draws, M, NPLAN, NSCORE, BUDGETS  # noqa: E402
from survey_share import SSurvey, pilot_villages, OUT as SS_OUT  # noqa: E402
from common import live_edges, cascade_sizes  # noqa: E402
from vmodel import village, kappa  # noqa: E402
from run3 import all_villages  # noqa: E402

OUT = os.path.join(HERE, "results", "adaptive")
RULES = ["random", "hub-first", "plan-check", "snowball"]
TARGETS = [0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20]       # round 0 = survey-share's 5% start
CHECK = {2: ("10", 2), 4: ("15", 15), 6: ("20", 3)}           # round -> (label, worlds seed tag)
R = 1.0


def size(t, n):
    return int(np.ceil(t * n - 1e-9))


def greedy_stop(LE, S, n, cands, kmax, stop=None):
    """common.greedy with objective 'mean', identical order; optionally stops once stop(chosen) is true."""
    chosen = []
    for _ in range(kmax):
        best, bv = None, np.inf
        for c in cands:
            if c in chosen:
                continue
            v = np.mean(cascade_sizes(LE, S, n, chosen + [c]))
            if v < bv:
                best, bv = c, v
        chosen = chosen + [best]
        if stop is not None and stop(chosen):
            break
    return chosen


def mpars(fit, j):
    return [(float(fit["alpha"][j]), fit["beta"], Bfull(fit["Bfree"]))] * M


def plan_inputs(v, rep):
    A, _ = village(v)
    n = len(A)
    p = R / (kappa(A) - 1)
    ns = max(2, int(round(0.03 * n)))
    kmax = int(np.ceil(0.15 * n))
    return A, n, p, ns, kmax, max(40, 2 * kmax)


# ---------------- selection ----------------
def select(args):
    """Households to add for one (rule, village) in round k, from the fit of round k-1."""
    ri, rule, v, j, rep, k, seen, fit = args
    t = time.time()
    A, n, p, ns, kmax, ncand = plan_inputs(v, rep)
    b = size(TARGETS[k], n) - len(seen)
    sset = set(seen)
    if rule == "random":
        perm = np.random.default_rng([v, rep, 2031]).permutation(n)
        new = [int(i) for i in perm[len(seen):len(seen) + b]]
        assert not (set(new) & sset)
    elif rule == "snowball":
        rng = np.random.default_rng([v, rep, 2036, k])
        named = sorted(set(np.flatnonzero(A[list(seen)].any(0))) - sset)     # named at the start of the round
        new = []
        for _ in range(b):
            pool = [i for i in named if i not in new]
            if not pool:
                pool = [i for i in range(n) if i not in sset and i not in new]
            new.append(int(rng.choice(pool)))
    else:
        S = SSurvey(v, rep, None, seen=seen)
        W, Ek = worlds(S, mpars(fit, j), np.random.default_rng([v, rep, 14, ri, k]))
        hub = [int(i) for i in np.argsort(-Ek, kind="stable") if i not in sset]
        if rule == "hub-first":
            new = hub[:b]
        else:
            Up, Sp = draws(n, NPLAN, ns, np.random.default_rng([v, rep, int(10 * R), 1]))
            cands = [int(i) for i in np.argsort(-Ek)[:ncand]]
            order = greedy_stop(live_edges(W, Up, p), Sp, n, cands, kmax,
                                stop=lambda ch: sum(c not in sset for c in ch) >= b)
            new = [c for c in order if c not in sset][:b]
            fill = b - len(new)
            new += [i for i in hub if i not in new][:fill]
    assert len(new) == b and len(set(new)) == b and not (set(new) & sset), (rule, v, k)
    return ri, v, new, time.time() - t


# ---------------- joint MAP fit (m3.fit_map with the gradient norm reported) ----------------
_F = {}


def fit_map_g(svs, x0=None, key=None):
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
    fun = lambda w: tuple(np.asarray(t, float) for t in f(jnp.asarray(w)))
    r = minimize(fun, w0, jac=True, method="L-BFGS-B", options=dict(maxiter=5000))
    g = fun(r.x)[1]
    return {k: np.asarray(v) for k, v in unpack(r.x).items()}, r.x, dict(success=bool(r.success), nit=int(r.nit), fun=float(r.fun),
                                                                         gnorm=float(np.linalg.norm(g)), gmax=float(np.abs(g).max()))


def run_rounds(rep, workers=9):
    os.makedirs(OUT, exist_ok=True)
    pool = get_context("fork").Pool(workers)          # fork before JAX starts in this process
    vs = all_villages()
    ss = np.load(os.path.join(SS_OUT, f"fits_rep{rep}.npz"))
    assert list(ss["villages"]) == vs
    seen = {(r, v): [int(i) for i in np.flatnonzero(SSurvey(v, rep, 0.05).seen)] for r in RULES for v in vs}
    order = {}
    js = dict(rep=rep, fits={}, sel_sec={}, fit_sec={}, seen={}, added={})
    save = {}
    fits, xs = {}, {}
    # round 0: joint MAP on the 5% surveys (one fit, shared by all rules)
    t = time.time()
    f0, x0, info = fit_map_g([SSurvey(v, rep, None, seen=seen[(RULES[0], v)]) for v in vs])
    js["fits"]["r0"] = dict(info, mu=float(f0["mu"]), alpha_sd=float(f0["alpha"].std()),
                            diff_vs_ss_p5=float(max(np.abs(f0[k] - ss[f"p5_map_{k}"]).max() for k in ("alpha", "mu", "beta", "Bfree"))))
    js["fit_sec"]["r0"] = time.time() - t
    print("r0", js["fits"]["r0"], flush=True)
    for r in RULES:
        fits[r], xs[r] = f0, x0
    for k in range(1, len(TARGETS)):
        t = time.time()
        tasks = [(ri, r, v, j, rep, k, seen[(r, v)], fits[r]) for ri, r in enumerate(RULES) for j, v in enumerate(vs)]
        tasks.sort(key=lambda a: (a[1] != "plan-check", -len(village(a[2])[0])))
        sec = {r: 0.0 for r in RULES}
        for ri, v, new, s in pool.imap_unordered(select, tasks):
            r = RULES[ri]
            order[(r, v, k)] = new
            sec[r] += s
        for r in RULES:
            for v in vs:
                seen[(r, v)] = seen[(r, v)] + order[(r, v, k)]
        js["sel_sec"][f"r{k}"] = dict(sec, wall=time.time() - t)
        xs_prev_random = xs["random"]
        for r in RULES:
            t = time.time()
            svs = [SSurvey(v, rep, None, seen=seen[(r, v)]) for v in vs]
            f, x, info = fit_map_g(svs)                 # cold start (gate G1: warm starts stopped early, see results file)
            fits[r], xs[r] = f, x
            rec = dict(info, mu=float(f["mu"]), alpha_sd=float(f["alpha"].std()), alpha_mean=float(f["alpha"].mean()),
                       beta=f["beta"].tolist(), Bfree=f["Bfree"].tolist())
            if r == "random" and k in (2, 6):
                tag = {2: "p10", 6: "p20"}[k]
                rec["diff_vs_ss"] = float(max(np.abs(f[q] - ss[f"{tag}_map_{q}"]).max() for q in ("alpha", "mu", "beta", "Bfree")))
                # warm-start refit, reported alongside (the original design)
                fw, _, iw = fit_map_g(svs, x0=xs_prev_random)
                rec["warm_diff_vs_ss"] = float(max(np.abs(fw[q] - ss[f"{tag}_map_{q}"]).max() for q in ("alpha", "mu", "beta", "Bfree")))
            js["fits"][f"{r}|r{k}"] = rec
            js["fit_sec"][f"{r}|r{k}"] = time.time() - t
            for q, val in f.items():
                save[f"{r}|r{k}|{q}"] = val
        print(f"round {k}", {r: (round(js['fits'][f'{r}|r{k}']['mu'], 3), js['fits'][f'{r}|r{k}']['nit'], js['fits'][f'{r}|r{k}']['success'])
                             for r in RULES}, js["sel_sec"][f"r{k}"], flush=True)
    js["seen"] = {f"{r}|{v}": seen[(r, v)] for r in RULES for v in vs}            # final order: 5% start, then rounds 1..6 appended
    js["added"] = {f"{r}|{v}|{k}": order[(r, v, k)] for r in RULES for v in vs for k in range(1, len(TARGETS))}
    for q, val in f0.items():
        save[f"r0|{q}"] = val
    np.savez_compressed(os.path.join(OUT, f"fits_rep{rep}.npz"), villages=np.array(vs), **save)
    json.dump(js, open(os.path.join(OUT, f"fits_rep{rep}.json"), "w"))
    pool.close()


# ---------------- checkpoint jobs ----------------
def job(args):
    v, rep = args
    t0 = time.time()
    z = np.load(os.path.join(OUT, f"fits_rep{rep}.npz"))
    js = json.load(open(os.path.join(OUT, f"fits_rep{rep}.json")))
    vs = list(z["villages"])
    j = vs.index(v)
    old = SSJOBS[(v, rep)]
    A, n, p, ns, kmax, ncand = plan_inputs(v, rep)
    thr = 0.25 * n
    Ks = [int(np.ceil(b * n)) for b in BUDGETS]
    Up, Sp = draws(n, NPLAN, ns, np.random.default_rng([v, rep, int(10 * R), 1]))
    Us, Ss = draws(n, NSCORE, ns, np.random.default_rng([v, rep, int(10 * R), 2]))
    LEt = live_edges(A[None].astype(float), Us, p)
    sc = lambda S: (lambda x: dict(mean=float(x.mean()), bad=float(np.mean(x > thr))))(cascade_sizes(LEt, Ss, n, S))
    scores = lambda order: {str(K): sc(order[:K]) for K in Ks}
    res = dict(v=v, rep=rep, n=n, Ks=Ks, empty=old["empty"], oracle=old["arms"]["oracle"], cp={}, sec={},
               empty_recomputed_equal=bool(abs(sc([])["mean"] - old["empty"]["mean"]) < 1e-12))
    full = {r: js["seen"][f"{r}|{v}"] for r in RULES}
    for k, (lab, wt) in CHECK.items():
        for r in RULES:
            seen = full[r][:size(TARGETS[k], n)]
            S = SSurvey(v, rep, None, seen=seen)
            fit = {q: z[f"{r}|r{k}|{q}"] for q in ("alpha", "mu", "beta", "Bfree")}
            cell = res["cp"].setdefault(lab, {}).setdefault(r, dict(seen=seen))
            t = time.time()
            W, Ek = worlds(S, mpars(fit, j), np.random.default_rng([v, rep, 13, wt]))
            o = greedy_stop(live_edges(W, Up, p), Sp, n, [int(i) for i in np.argsort(-Ek)[:ncand]], kmax)
            cell["MAP-pooled"] = dict(order=o, scores=scores(o)); res["sec"][f"MAP@{lab}|{r}"] = time.time() - t
            t = time.time()
            obs = S.AS.sum(1)
            o = greedy_stop(live_edges(S.AS[None].astype(float), Up, p), Sp, n, [int(i) for i in np.argsort(-obs)[:ncand]], kmax)
            cell["observed"] = dict(order=o, scores=scores(o)); res["sec"][f"obs@{lab}|{r}"] = time.time() - t
            bl = [int(i) for i in np.argsort(-obs, kind="stable")[:kmax]]
            cell["blind"] = dict(order=bl, scores=scores(bl))
    res["t"] = time.time() - t0
    print(f"v{v} rep{rep} n{n} {res['t']:.0f}s", flush=True)
    return res


SSJOBS = {}


def load_ss():
    for r in map(json.loads, open(os.path.join(SS_OUT, "jobs.jsonl"))):
        SSJOBS[(r["v"], r["rep"])] = dict(empty=r["empty"], arms=dict(oracle=r["arms"]["oracle"]),
                                          ss={st: {a: r["arms"][st][a]["order"] for a in ("MAP-pooled", "observed", "blind")}
                                              for st in ("10", "20")})


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    c = sys.argv[1]
    if c == "rounds":
        run_rounds(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 9)
    elif c in ("pilot", "jobs"):
        load_ss()
        pp = os.path.join(OUT, "pilot.jsonl" if c == "pilot" else "jobs.jsonl")
        done = {(r["v"], r["rep"]) for r in map(json.loads, open(pp))} if os.path.exists(pp) else set()
        if c == "pilot":
            jobs, w = [(v, 0) for v in pilot_villages()], 3
        else:
            reps = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0, 1]
            jobs, w = [(v, rep) for rep in reps for v in all_villages()], int(sys.argv[2]) if len(sys.argv) > 2 else 9
        jobs = sorted([x for x in jobs if x not in done], key=lambda x: -len(village(x[0])[0]))
        with get_context("fork").Pool(w) as pool:
            for r in pool.imap_unordered(job, jobs):
                with open(pp, "a") as fh:
                    fh.write(json.dumps(r) + "\n")
