"""EXPLORATORY controls for the adaptive-survey result (ideas/spec-adaptive-controls-2026-12-08.md).
python adaptive_controls.py fit <rep>               interviewee orders for the 3 rules + cold joint MAP fits at 10% and 20%
                                                    -> results/adaptive_controls/fits_rep<rep>.npz/.json (no scores)
python adaptive_controls.py pilot [workers]         9 villages (3 smallest, 3 median, 3 largest), rep 0, plus the reproduction
                                                    of adaptive hub-first MAP-pooled at 10% -> pilot.jsonl (gate + seconds only)
python adaptive_controls.py jobs [workers] [reps]   68 villages x reps -> jobs.jsonl
Random and adaptive hub-first are reused from results/adaptive/jobs.jsonl (same oracle, L(empty), planning and scoring draws)."""
import os, sys, json, time
from multiprocessing import get_context
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from adaptive import fit_map_g, greedy_stop, mpars, plan_inputs, size, R, OUT as AD_OUT  # noqa: E402
from run_budget import worlds, draws, NPLAN, NSCORE, BUDGETS  # noqa: E402
from survey_share import SSurvey  # noqa: E402
from ablation import pilot_villages  # noqa: E402
from common import live_edges, cascade_sizes  # noqa: E402
from vmodel import village  # noqa: E402
from run3 import all_villages  # noqa: E402

OUT = os.path.join(HERE, "results", "adaptive_controls")
RULES = ["hub-one-shot", "most-named", "true-degree"]
CPS = {"10": (0.10, 2), "20": (0.20, 3)}          # label -> (share, worlds seed tag), as in adaptive.py


def orders_for(v, rep, j, f0):
    """Full nested interviewee order up to 20% for each rule: the random 5% start, then the ranked additions."""
    A, _ = village(v)
    n = len(A)
    perm = np.random.default_rng([v, rep, 2031]).permutation(n)
    pos = np.empty(n, int); pos[perm] = np.arange(n)
    start = [int(i) for i in perm[:size(0.05, n)]]
    rest = [i for i in range(n) if i not in set(start)]
    n20 = size(0.20, n) - len(start)
    out = {}
    S = SSurvey(v, rep, None, seen=start)
    _, Ek = worlds(S, mpars(f0, j), np.random.default_rng([v, rep, 14, 99, 0]))      # Ek does not depend on the rng
    hub = [int(i) for i in np.argsort(-Ek, kind="stable") if i not in set(start)]
    out["hub-one-shot"] = start + hub[:n20]
    named = A[start].sum(0)
    out["most-named"] = start + sorted(rest, key=lambda i: (-named[i], pos[i]))[:n20]
    deg = A.sum(1)
    out["true-degree"] = start + sorted(rest, key=lambda i: (-deg[i], pos[i]))[:n20]
    return {r: [int(i) for i in o] for r, o in out.items()}


def run_fit(rep):
    os.makedirs(OUT, exist_ok=True)
    vs = all_villages()
    ad = np.load(os.path.join(AD_OUT, f"fits_rep{rep}.npz"))
    assert list(ad["villages"]) == vs
    f0 = {q: ad[f"r0|{q}"] for q in ("alpha", "mu", "beta", "Bfree")}
    adj = json.load(open(os.path.join(AD_OUT, f"fits_rep{rep}.json")))
    js = dict(rep=rep, seen={}, fits={}, checks={})
    t = time.time()
    for j, v in enumerate(vs):
        for r, o in orders_for(v, rep, j, f0).items():
            js["seen"][f"{r}|{v}"] = o
    js["sec_orders"] = time.time() - t
    # check: one-shot's first round equals adaptive hub-first's round-1 additions (same fit, same Ek)
    js["checks"]["oneshot_round1_equals_adaptive"] = sum(
        js["seen"][f"hub-one-shot|{v}"][size(0.05, len(village(v)[0])):size(0.075, len(village(v)[0]))] == adj["added"][f"hub-first|{v}|1"] for v in vs)
    save = dict(villages=np.array(vs))
    for r in RULES:
        for lab, (s, _) in CPS.items():
            t = time.time()
            svs = [SSurvey(v, rep, None, seen=js["seen"][f"{r}|{v}"][:size(s, len(village(v)[0]))]) for v in vs]
            f, x, info = fit_map_g(svs)
            for q, val in f.items():
                save[f"{r}|{lab}|{q}"] = val
            js["fits"][f"{r}|{lab}"] = dict(info, mu=float(f["mu"]), alpha_sd=float(f["alpha"].std()), sec=time.time() - t)
            print(r, lab, js["fits"][f"{r}|{lab}"], flush=True)
    print("checks", js["checks"], "of", len(vs))
    np.savez_compressed(os.path.join(OUT, f"fits_rep{rep}.npz"), **save)
    json.dump(js, open(os.path.join(OUT, f"fits_rep{rep}.json"), "w"))


ADJOBS = {}


def load_ad():
    for r in map(json.loads, open(os.path.join(AD_OUT, "jobs.jsonl"))):
        ADJOBS[(r["v"], r["rep"])] = r


def job(args):
    v, rep, verify = args
    t0 = time.time()
    old = ADJOBS[(v, rep)]
    z = np.load(os.path.join(OUT, f"fits_rep{rep}.npz"))
    js = json.load(open(os.path.join(OUT, f"fits_rep{rep}.json")))
    vs = list(z["villages"])
    j = vs.index(v)
    A, n, p, ns, kmax, ncand = plan_inputs(v, rep)
    thr = 0.25 * n
    Ks = [int(np.ceil(b * n)) for b in BUDGETS]
    Up, Sp = draws(n, NPLAN, ns, np.random.default_rng([v, rep, int(10 * R), 1]))
    Us, Ss = draws(n, NSCORE, ns, np.random.default_rng([v, rep, int(10 * R), 2]))
    LEt = live_edges(A[None].astype(float), Us, p)
    sc = lambda S: (lambda x: dict(mean=float(x.mean()), bad=float(np.mean(x > thr))))(cascade_sizes(LEt, Ss, n, S))
    scores = lambda order: {str(K): sc(order[:K]) for K in Ks}
    res = dict(v=v, rep=rep, n=n, Ks=Ks, empty=old["empty"], oracle=old["oracle"], cp={}, sec={}, gate={})
    res["gate"]["empty_equal"] = sc([])["mean"] == old["empty"]["mean"]
    if verify:                                   # adaptive hub-first MAP-pooled at 10% from its saved fit
        t = time.time()
        az = np.load(os.path.join(AD_OUT, f"fits_rep{rep}.npz"))
        seen = old["cp"]["10"]["hub-first"]["seen"]
        S = SSurvey(v, rep, None, seen=seen)
        fit = {q: az[f"hub-first|r2|{q}"] for q in ("alpha", "mu", "beta", "Bfree")}
        W, Ek = worlds(S, mpars(fit, j), np.random.default_rng([v, rep, 13, 2]))
        o = greedy_stop(live_edges(W, Up, p), Sp, n, [int(i) for i in np.argsort(-Ek)[:ncand]], kmax)
        res["gate"]["adaptive_hub10_order_equal"] = o == old["cp"]["10"]["hub-first"]["MAP-pooled"]["order"]
        res["gate"]["adaptive_hub10_scores_equal"] = scores(o) == old["cp"]["10"]["hub-first"]["MAP-pooled"]["scores"]
        res["sec"]["verify"] = time.time() - t
        del W
    for lab, (s, wt) in CPS.items():
        for r in RULES:
            seen = js["seen"][f"{r}|{v}"][:size(s, n)]
            S = SSurvey(v, rep, None, seen=seen)
            fit = {q: z[f"{r}|{lab}|{q}"] for q in ("alpha", "mu", "beta", "Bfree")}
            cell = res["cp"].setdefault(lab, {}).setdefault(r, dict(seen=seen))
            t = time.time()
            W, Ek = worlds(S, mpars(fit, j), np.random.default_rng([v, rep, 13, wt]))
            o = greedy_stop(live_edges(W, Up, p), Sp, n, [int(i) for i in np.argsort(-Ek)[:ncand]], kmax)
            cell["MAP-pooled"] = dict(order=o, scores=scores(o)); res["sec"][f"MAP@{lab}|{r}"] = time.time() - t
            del W
            t = time.time()
            obs = S.AS.sum(1)
            o = greedy_stop(live_edges(S.AS[None].astype(float), Up, p), Sp, n, [int(i) for i in np.argsort(-obs)[:ncand]], kmax)
            cell["observed"] = dict(order=o, scores=scores(o)); res["sec"][f"obs@{lab}|{r}"] = time.time() - t
            bl = [int(i) for i in np.argsort(-obs, kind="stable")[:kmax]]
            cell["blind"] = dict(order=bl, scores=scores(bl))
    res["t"] = time.time() - t0
    res["t_noverify"] = res["t"] - res["sec"].get("verify", 0.0)
    print(f"v{v} rep{rep} n{n} {res['t']:.0f}s", flush=True)
    return res


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    c = sys.argv[1]
    if c == "fit":
        run_fit(int(sys.argv[2]))
    elif c in ("pilot", "jobs"):
        load_ad()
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
