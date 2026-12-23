"""Fixed-budget immunisation with M3 (spec-budget-M3-2026-12-01.md).
python run_budget.py fit <rep>          MAP + VI + NUTS on replicate rep (68 villages) -> results/budget_M3/fits_rep<rep>.npz/.json
python run_budget.py jobs [workers]     planner jobs (68 villages x 3 reps x R in {1.0, 1.2}) -> results/budget_M3/jobs.jsonl
python run_budget.py one v rep R        one job (timing)"""
import os, sys, json, time
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "cascade"))
from m3 import VSurvey, build, fit_map, fit_vi, fit_nuts, vi_draws, Bfull, FREE  # noqa: E402
from common import live_edges, cascade_sizes, greedy  # noqa: E402
from vmodel import kappa  # noqa: E402
from run3 import all_villages  # noqa: E402

OUT = os.path.join(HERE, "results", "budget_M3")
M, NPLAN, NPLAN_OR, NSCORE = 100, 1000, 2000, 5000
BUDGETS = [0.05, 0.10, 0.15]
ARMS = ["MAP", "VI", "NUTS", "oracle", "observed"]


def draws(n, R, s, rng):
    """CRN cascade draws with s seeds each (seeds uniform over all households; immunised seeds start nothing)."""
    iu = np.triu_indices(n, 1)
    U = rng.random((R, len(iu[0])))
    S = np.array([rng.choice(n, s, replace=False) for _ in range(R)])
    return U, S


def run_fit(rep):
    os.makedirs(OUT, exist_ok=True)
    vs = all_villages()
    svs = build(rep, vs)
    t0 = time.time()
    mp, minfo = fit_map(svs)
    t1 = time.time()
    loc, scale, vinfo = fit_vi(svs, seed=rep)
    t2 = time.time()
    ns, div = fit_nuts(svs, seed=rep)
    t3 = time.time()
    from numpyro.diagnostics import split_gelman_rubin, effective_sample_size
    diag = {k: dict(rhat_max=float(np.max(split_gelman_rubin(ns[k]))), ess_min=float(np.min(effective_sample_size(ns[k])))) for k in ns}
    flat = {k: v.reshape(-1, *v.shape[2:]) for k, v in ns.items()}
    idx = np.linspace(0, len(flat["mu"]) - 1, M).astype(int)
    thin = {k: v[idx] for k, v in flat.items()}
    # ESS of the 100 kept draws (C3-style check), per alpha_v
    ess100 = effective_sample_size(thin["alpha"][None])
    save = dict(villages=np.array(vs), **{f"map_{k}": v for k, v in mp.items()}, **{f"vi_loc_{k}": v for k, v in loc.items()},
                **{f"vi_scale_{k}": v for k, v in scale.items()}, **{f"nuts_{k}": v for k, v in thin.items()},
                **{f"nutsall_{k}": flat[k] for k in ("mu", "beta", "Bfree")}, nutsall_alpha5=flat["alpha"][:, :5])
    np.savez_compressed(os.path.join(OUT, f"fits_rep{rep}.npz"), **save)
    js = dict(rep=rep, n_villages=len(vs), map=minfo, vi=vinfo, nuts_divergences=div, nuts_diag=diag,
              ess_alpha_100kept=dict(min=float(ess100.min()), median=float(np.median(ess100))),
              seconds=dict(map=t1 - t0, vi=t2 - t1, nuts=t3 - t2),
              summary={"MAP": dict(mu=float(mp["mu"]), beta=mp["beta"].tolist(), Bfree=mp["Bfree"].tolist(), alpha5=mp["alpha"][:5].tolist()),
                       "VI": dict(mu=(float(loc["mu"]), float(scale["mu"])), beta=(loc["beta"].tolist(), scale["beta"].tolist()),
                                  Bfree=(loc["Bfree"].tolist(), scale["Bfree"].tolist()), alpha5=(loc["alpha"][:5].tolist(), scale["alpha"][:5].tolist())),
                       "NUTS": dict(mu=(float(flat["mu"].mean()), float(flat["mu"].std())), beta=(flat["beta"].mean(0).tolist(), flat["beta"].std(0).tolist()),
                                    Bfree=(flat["Bfree"].mean(0).tolist(), flat["Bfree"].std(0).tolist()),
                                    alpha5=(flat["alpha"][:, :5].mean(0).tolist(), flat["alpha"][:, :5].std(0).tolist()))})
    json.dump(js, open(os.path.join(OUT, f"fits_rep{rep}.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in js.items() if k != "summary"}, indent=1))
    return js


def param_draws(z, arm, j, rng):
    """List of M (alpha_v, beta, Bfull) for village index j."""
    if arm == "MAP":
        return [(float(z["map_alpha"][j]), z["map_beta"], Bfull(z["map_Bfree"]))] * M
    if arm == "VI":
        loc = {k: z[f"vi_loc_{k}"] for k in ("alpha", "beta", "Bfree")}
        sc = {k: z[f"vi_scale_{k}"] for k in ("alpha", "beta", "Bfree")}
        d = vi_draws(loc, sc, M, rng)
        return [(float(d["alpha"][m, j]), d["beta"][m], Bfull(d["Bfree"][m])) for m in range(M)]
    return [(float(z["nuts_alpha"][m, j]), z["nuts_beta"][m], Bfull(z["nuts_Bfree"][m])) for m in range(M)]


def worlds(s, pars, rng):
    n = s.n
    hid = ~s.sp
    seen_a = s.A[s.iu][s.sp]
    out = np.empty((len(pars), n, n))
    Ek = np.zeros(n)
    for m, (al, be, B) in enumerate(pars):
        p = -np.expm1(-np.exp(s.eta_pairs(al, be, B)))
        w = np.zeros(len(p))
        w[s.sp] = seen_a
        w[hid] = rng.random(hid.sum()) < p[hid]
        W = np.zeros((n, n)); W[s.iu] = w
        out[m] = W + W.T
        P = np.zeros((n, n)); P[s.iu] = np.where(hid, p, 0)
        Ek += (P + P.T).sum(1) / len(pars)
    return out, s.AS.sum(1) + Ek


def job(args):
    v, rep, R = args
    t0 = time.time()
    z = np.load(os.path.join(OUT, f"fits_rep{rep}.npz"))
    j = list(z["villages"]).index(v)
    s = VSurvey(v, rep)
    A, n = s.A, s.n
    p = R / (kappa(A) - 1)
    ns = max(2, int(round(0.03 * n)))
    kmax = int(np.ceil(0.15 * n))
    ncand = max(40, 2 * kmax)
    thr = 0.25 * n
    Ks = [int(np.ceil(b * n)) for b in BUDGETS]
    Up, Sp = draws(n, NPLAN, ns, np.random.default_rng([v, rep, int(10 * R), 1]))
    plans = {}
    for ai, arm in enumerate(ARMS):
        if arm == "oracle":
            Uo, So = draws(n, NPLAN_OR, ns, np.random.default_rng([v, rep, int(10 * R), 3]))
            LE, S_, cands = live_edges(A[None].astype(float), Uo, p), So, [int(i) for i in np.argsort(-A.sum(1))[:ncand]]
        elif arm == "observed":
            LE, S_, cands = live_edges(s.AS[None].astype(float), Up, p), Sp, [int(i) for i in np.argsort(-s.AS.sum(1))[:ncand]]
        else:
            pars = param_draws(z, arm, j, np.random.default_rng([v, rep, 14, ai]))
            W, Ek = worlds(s, pars, np.random.default_rng([v, rep, 13]))
            LE, S_, cands = live_edges(W, Up, p), Sp, [int(i) for i in np.argsort(-Ek)[:ncand]]
        for obj in ("mean", "bad"):
            plans[(arm, obj)] = [int(i) for i in greedy(LE, S_, n, cands, kmax, thr, obj)[-1]]
    Us, Ss = draws(n, NSCORE, ns, np.random.default_rng([v, rep, int(10 * R), 2]))
    LEt = live_edges(A[None].astype(float), Us, p)
    sc = lambda S: (lambda x: (float(x.mean()), float(np.mean(x > thr))))(cascade_sizes(LEt, Ss, n, S))
    empty = sc([])
    res = dict(v=v, rep=rep, R=R, n=n, p=p, n_seeds=ns, kmax=kmax, Ks=Ks, empty=dict(mean=empty[0], bad=empty[1]), arms={})
    for (arm, obj), order in plans.items():
        res["arms"].setdefault(arm, {})[obj] = dict(order=order, scores={str(K): dict(zip(("mean", "bad"), sc(order[:K]))) for K in Ks})
    res["t"] = time.time() - t0
    print(f"v{v} rep{rep} R{R} n{n} {res['t']:.0f}s", flush=True)
    return res


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    c = sys.argv[1]
    if c == "fit":
        run_fit(int(sys.argv[2]))
    elif c == "one":
        r = job((int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])))
        print(json.dumps({k: v for k, v in r.items() if k != "arms"}), {a: {o: x["scores"] for o, x in d.items()} for a, d in r["arms"].items()})
    elif c == "jobs":
        pp = os.path.join(OUT, "jobs.jsonl")
        done = {(r["v"], r["rep"], r["R"]) for r in map(json.loads, open(pp))} if os.path.exists(pp) else set()
        from vmodel import village
        jobs = [(v, rep, R) for rep in range(3) for v in all_villages() for R in (1.0, 1.2) if (v, rep, R) not in done]
        jobs.sort(key=lambda j: -len(village(j[0])[0]))
        with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 9) as pool:
            for r in pool.imap_unordered(job, jobs):
                with open(pp, "a") as fh:
                    fh.write(json.dumps(r) + "\n")
