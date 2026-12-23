"""Run 1 of ideas/spec-overnight-2026-12-15.md: the safety target (run 3's decision rule) with M3 on survey-share's 20% random surveys.
Arms: M3-NUTS (survey-share p20_nuts draws, 100 worlds), M3-MAP (p20_map, 100 worlds), M3-VI (m3.fit_vi, mean-field, fitted here on
the same 20% surveys; 100 draws), observed, r0p (run 3), oracle.
python safety_m3.py vifit               M3-VI fits for reps 0, 1 -> results/safety_m3/vi_rep<rep>.npz/.json
python safety_m3.py pilot [workers]    3 villages (smallest, median, largest) x rep 0 x R {1.0, 1.2}; gates + seconds only
python safety_m3.py jobs [workers]     68 villages x reps 0,1 x R {1.0, 1.2} -> results/safety_m3/jobs.jsonl
python safety_m3.py summary"""
import os, sys, json, time
from multiprocessing import get_context
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from survey_share import SSurvey, pars_for, pilot_villages, OUT as SS_OUT  # noqa: E402
from run_budget import worlds, draws, NPLAN  # noqa: E402
from m3 import Bfull  # noqa: E402
from common import make_draws, live_edges, cascade_sizes, greedy  # noqa: E402
from vmodel import village, kappa  # noqa: E402
import run3  # noqa: E402
from run3 import all_villages, r0p_world, DELTA, KMAX, NCAND, R_PLAN, R_EVAL  # noqa: E402

OUT = os.path.join(HERE, "results", "safety_m3")
RS, REPS, SHARE = [1.0, 1.2], [0, 1], 0.20
ARMS = ["M3-NUTS", "M3-MAP", "M3-VI", "observed", "r0p", "oracle"]


def vifit():
    from m3 import fit_vi
    for rep in REPS:
        t = time.time()
        svs = [SSurvey(v, rep, SHARE) for v in all_villages()]
        loc, scale, info = fit_vi(svs, seed=rep)
        np.savez_compressed(os.path.join(OUT, f"vi_rep{rep}.npz"), **{f"loc_{k}": x for k, x in loc.items()}, **{f"scale_{k}": x for k, x in scale.items()})
        json.dump(dict(info, seconds=time.time() - t), open(os.path.join(OUT, f"vi_rep{rep}.json"), "w"))
        print(rep, info, time.time() - t, flush=True)


def vi_pars(rep, j, v):
    from m3 import vi_draws
    z = np.load(os.path.join(OUT, f"vi_rep{rep}.npz"))
    loc = {k[4:]: z[k] for k in z.files if k.startswith("loc_")}
    scale = {k[6:]: z[k] for k in z.files if k.startswith("scale_")}
    d = vi_draws(loc, scale, 100, np.random.default_rng([v, rep, 20]))
    return [(float(d["alpha"][m, j]), d["beta"][m], Bfull(d["Bfree"][m])) for m in range(100)]
UNSAFE = 0.12


def job(args):
    v, rep, R = args[:3]
    pilot = len(args) > 3 and args[3]
    t0 = time.time()
    z = np.load(os.path.join(SS_OUT, f"fits_rep{rep}.npz"))
    j = list(z["villages"]).index(v)
    S = SSurvey(v, rep, SHARE)
    A, n, O, seen = S.A, S.n, S.O, S.seen
    p = R / (kappa(A) - 1)
    thr = 0.25 * n
    # run 3's draws: rr = 0, f = 0.2 -> tag int(100 f) = 20; plan and eval draws use different seeds
    Up, Sp = make_draws(n, R_PLAN, np.random.default_rng([v, rep, int(10 * R), 1, 0, 20]))
    Ue, Se = make_draws(n, R_EVAL, np.random.default_rng([v, rep, int(10 * R), 2, 0, 20]))
    LEt = live_edges(A[None].astype(float), Ue, p)
    bad = lambda LE, St, rem: float(np.mean(cascade_sizes(LE, St, n, rem) > thr))
    cands = [int(i) for i in np.argsort(-np.where(O, A, 0).sum(1))[:NCAND]]      # run 3: top 20 by observed degree, all arms
    W = {}
    sec = {}
    for arm, kind in (("M3-NUTS", "nuts"), ("M3-MAP", "map")):
        t = time.time()
        W[arm], _ = worlds(S, pars_for(z, "p20", kind, j), np.random.default_rng([v, rep, 13, 3]))   # survey-share's 20% worlds seed
        sec[f"worlds_{arm}"] = time.time() - t
    t = time.time()
    W["M3-VI"], _ = worlds(S, vi_pars(rep, j, v), np.random.default_rng([v, rep, 13, 3]))
    sec["worlds_M3-VI"] = time.time() - t
    W["observed"] = S.AS[None].astype(float)
    W["r0p"], pi = r0p_world(A, O, seen, p)
    W["oracle"] = A[None].astype(float)
    res = dict(v=v, rep=rep, R=R, n=n, p=p, n_seen=int(seen.sum()), pi_r0p=pi, cands=cands, truth_none=bad(LEt, Se, []),
               arm={}, gate={}, sec=sec)
    for m in ARMS:
        t = time.time()
        LEp, LEe = live_edges(W[m], Up, p), live_edges(W[m], Ue, p)
        sets = greedy(LEp, Sp, n, cands, KMAX, thr, "bad")
        own = [bad(LEe, Se, s) for s in sets]
        tru = [bad(LEt, Se, s) for s in sets]
        ok = [i for i, x in enumerate(own) if x <= DELTA]
        ki = ok[0] if ok else KMAX - 1
        res["arm"][m] = dict(order=[int(x) for x in sets[-1]], own=own, truth=tru, k=ki + 1, feasible=bool(ok),
                             own_bad=own[ki], truth_bad=tru[ki], own_none=bad(LEe, Se, []),
                             meandeg=float(W[m].sum((1, 2)).mean() / n))
        sec[m] = time.time() - t
    if pilot:
        # gate 1 (reproduction): run 3's own code path on the same survey gives the same observed-arm order
        Up3, Sp3 = run3.make_draws(n, run3.R_PLAN, np.random.default_rng([v, rep, int(10 * R), 1, 0, int(100 * 0.2)]))
        c3 = list(np.argsort(-np.where(O, A, 0).sum(1))[:run3.NCAND])
        s3 = run3.greedy(run3.live_edges(np.where(O, A, 0)[None].astype(float), Up3, p), Sp3, n, c3, run3.KMAX, thr, "bad")
        res["gate"]["observed_order_equals_run3"] = [int(x) for x in s3[-1]] == res["arm"]["observed"]["order"]
        # gate 2 (fit reuse): loaded NUTS draws -> survey-share's NUTS-pooled@20 order at R = 1 ('mean' greedy, its draws)
        if R == 1.0:
            ss = next(r for r in map(json.loads, open(os.path.join(SS_OUT, "jobs.jsonl"))) if r["v"] == v and r["rep"] == rep)
            kmax = int(np.ceil(0.15 * n)); ns = max(2, int(round(0.03 * n)))
            Upm, Spm = draws(n, NPLAN, ns, np.random.default_rng([v, rep, 10, 1]))
            Wn, Ek = worlds(S, pars_for(z, "p20", "nuts", j), np.random.default_rng([v, rep, 13, 3]))
            cm = [int(i) for i in np.argsort(-Ek)[:max(40, 2 * kmax)]]
            o = [int(i) for i in greedy(live_edges(Wn, Upm, p), Spm, n, cm, kmax, thr, "mean")[-1]]
            res["gate"]["nuts_order_equals_survey_share"] = o == ss["arms"]["20"]["NUTS-pooled"]["order"]
        res["gate"]["seen_equals_survey_share"] = [int(i) for i in np.flatnonzero(seen)] == ss_seen(v, rep)
    res["t"] = time.time() - t0
    if pilot:
        res["arm"] = {m: {} for m in res["arm"]}            # scores closed in the pilot
        res.pop("truth_none")
    print(f"v{v} rep{rep} R{R} n{n} {res['t']:.0f}s " + (json.dumps(res["gate"]) if pilot else ""), flush=True)
    return res


def ss_seen(v, rep):
    for r in map(json.loads, open(os.path.join(SS_OUT, "jobs.jsonl"))):
        if r["v"] == v and r["rep"] == rep:
            return r["seen"]["20"]


def summary():
    from summ_budget import vboot
    rows = [json.loads(l) for l in open(os.path.join(OUT, "jobs.jsonl"))]
    out = dict(n_jobs=len(rows), unsafe={}, k={}, infeasible={}, truth_bad={}, diff={})
    unsafe = lambda x, m: float(x["arm"][m]["truth_bad"] > UNSAFE)
    for Rsel, lab in ((None, "pooled"), (1.0, "R1.0"), (1.2, "R1.2")):
        rs = [x for x in rows if Rsel is None or x["R"] == Rsel]
        mci = lambda f: dict(mean=float(np.mean([f(x) for x in rs])), se=vboot(rs, f), n=len(rs))
        for m in ARMS:
            out["unsafe"][f"{lab}|{m}"] = mci(lambda x, m=m: unsafe(x, m))
            out["k"][f"{lab}|{m}"] = mci(lambda x, m=m: x["arm"][m]["k"])
            out["infeasible"][f"{lab}|{m}"] = mci(lambda x, m=m: float(not x["arm"][m]["feasible"]))
            out["truth_bad"][f"{lab}|{m}"] = mci(lambda x, m=m: x["arm"][m]["truth_bad"])
        for a, b in (("observed", "M3-MAP"), ("M3-MAP", "M3-NUTS"), ("observed", "M3-NUTS"), ("r0p", "M3-NUTS")):
            out["diff"][f"{lab}|unsafe|{a}-{b}"] = mci(lambda x, a=a, b=b: unsafe(x, a) - unsafe(x, b))
        out["diff"][f"{lab}|k|M3-NUTS-M3-MAP"] = mci(lambda x: x["arm"]["M3-NUTS"]["k"] - x["arm"]["M3-MAP"]["k"])
    d1, d2 = out["diff"]["pooled|unsafe|observed-M3-MAP"], out["diff"]["pooled|unsafe|M3-MAP-M3-NUTS"]
    V = {}
    V["S1"] = dict(obs_minus_map=d1, map_minus_nuts=d2, holds=bool(d1["mean"] > 2 * d1["se"] and d2["mean"] > 2 * d2["se"]))
    V["S2"] = dict(nuts_unsafe=out["unsafe"]["pooled|M3-NUTS"], holds=bool(out["unsafe"]["pooled|M3-NUTS"]["mean"] <= 0.30))
    dk = out["diff"]["pooled|k|M3-NUTS-M3-MAP"]
    V["S3"] = dict(nuts_minus_map_k=dk, holds=bool(dk["mean"] > 0))
    out["predictions"] = V
    out["verdicts"] = {k: ("SUPPORTED" if x["holds"] else "NOT SUPPORTED") for k, x in V.items()}
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    L = [f"{k}: {x['mean']:.3f} ({x['se']:.3f})" for sec in ("unsafe", "k", "infeasible", "truth_bad", "diff") for k, x in out[sec].items()]
    open(os.path.join(OUT, "summary.txt"), "w").write("\n".join(L) + "\n" + json.dumps(out["verdicts"]) + "\n")
    print("\n".join(L)); print(out["verdicts"])


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    c = sys.argv[1]
    if c == "summary":
        summary(); sys.exit()
    if c == "vifit":
        vifit(); sys.exit()
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    if c == "pilot":
        pp = os.path.join(OUT, "pilot.jsonl")
        jobs = [(v, 0, R, True) for v in pilot_villages() for R in RS]
    else:
        pp = os.path.join(OUT, "jobs.jsonl")
        done = {(r["v"], r["rep"], r["R"]) for r in map(json.loads, open(pp))} if os.path.exists(pp) else set()
        jobs = [(v, rep, R) for rep in REPS for v in all_villages() for R in RS if (v, rep, R) not in done]
    jobs.sort(key=lambda x: -len(village(x[0])[0]))
    t = time.time()
    with get_context("fork").Pool(w) as pool:
        for r in pool.imap_unordered(job, jobs):
            with open(pp, "a") as fh:
                fh.write(json.dumps(r) + "\n")
    print(f"wall {time.time() - t:.0f}s")
