"""Why Ek-rank beats the greedy (ideas/spec-greedy-check-2026-12-08.md). Rep 0, random 10% survey, MAP-pooled p10, R = 1.0.
python greedy_check.py pilot      9 jobs at 9 workers -> results/greedy_check/pilot.jsonl (prints gate + seconds only)
python greedy_check.py jobs [w]   68 villages, rep 0 -> results/greedy_check/jobs.jsonl
python greedy_check.py summary    regret tables + predictions -> summary.json"""
import os, sys, json, time
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "cascade"))
from survey_share import SSurvey, pars_for, SHARES, OUT as SS_OUT  # noqa: E402
from run_budget import worlds, draws, M, NPLAN, NSCORE, BUDGETS  # noqa: E402
from common import live_edges, cascade_sizes, greedy  # noqa: E402
from vmodel import village, kappa  # noqa: E402
from run3 import all_villages  # noqa: E402

OUT = os.path.join(HERE, "results", "greedy_check")
R, REP, ST = 1.0, 0, "10"
NPLAN_BIG, M_BIG = 5000, 500
_OLD = None


def old_jobs():
    global _OLD
    if _OLD is None:
        _OLD = {(r["v"], r["rep"]): r for r in map(json.loads, open(os.path.join(SS_OUT, "jobs.jsonl")))}
    return _OLD


_AB = None


def ablation_jobs():
    global _AB
    if _AB is None:
        _AB = {(r["v"], r["rep"]): r for r in map(json.loads, open(os.path.join(HERE, "results", "ablation", "jobs.jsonl")))}
    return _AB


def job(v):
    t0 = time.time()
    rep = REP
    old = old_jobs()[(v, rep)]
    z = np.load(os.path.join(SS_OUT, f"fits_rep{rep}.npz"))
    j = list(z["villages"]).index(v)
    A, _ = village(v)
    n = len(A)
    p = R / (kappa(A) - 1)
    ns = max(2, int(round(0.03 * n)))
    kmax = int(np.ceil(0.15 * n))
    ncand = max(40, 2 * kmax)
    thr = 0.25 * n
    Ks = [int(np.ceil(b * n)) for b in BUDGETS]
    si = SHARES.index(0.10)
    S = SSurvey(v, rep, 0.10)
    Us, Ss = draws(n, NSCORE, ns, np.random.default_rng([v, rep, int(10 * R), 2]))
    LEt = live_edges(A[None].astype(float), Us, p)
    sc = lambda O: (lambda x: dict(mean=float(x.mean()), bad=float(np.mean(x > thr))))(cascade_sizes(LEt, Ss, n, O))
    scores = lambda order: {str(K): sc(order[:K]) for K in Ks}
    gr = lambda LE, Sp, c: [int(i) for i in greedy(LE, Sp, n, c, kmax, thr, "mean")[-1]]
    res = dict(v=v, rep=rep, n=n, p=p, Ks=Ks, empty=sc([]), arms={}, sec={}, gate={}, diag={})
    res["gate"]["empty_equal"] = res["empty"] == old["empty"]
    res["gate"]["seen_equal"] = [int(i) for i in np.flatnonzero(S.seen)] == old["seen"][ST]
    Up, Sp = draws(n, NPLAN, ns, np.random.default_rng([v, rep, int(10 * R), 1]))
    Ub, Sb = draws(n, NPLAN_BIG, ns, np.random.default_rng([v, rep, int(10 * R), 5]))
    pars = pars_for(z, f"p{ST}", "map", j)
    W, Ek = worlds(S, pars, np.random.default_rng([v, rep, 13, si]))
    cands = [int(i) for i in np.argsort(-Ek)[:ncand]]
    kW = np.array([kappa(w) for w in W])
    res["diag"] = dict(kappa_true=float(kappa(A)), kappa_worlds=float(kW.mean()), sd_true=float(A.sum(1).std()),
                       sd_worlds=float(np.mean([w.sum(1).std() for w in W])))
    # G0 (reproduction)
    t = time.time()
    o = gr(live_edges(W, Up, p), Sp, cands)
    res["arms"]["G0"] = dict(order=o, scores=scores(o)); res["sec"]["G0"] = time.time() - t
    res["gate"]["G0_order_equal"] = o == old["arms"][ST]["MAP-pooled"]["order"]
    res["gate"]["G0_scores_equal"] = res["arms"]["G0"]["scores"] == old["arms"][ST]["MAP-pooled"]["scores"]
    # Ek-rank
    er = [int(i) for i in np.argsort(-Ek, kind="stable")[:kmax]]
    res["arms"]["Ek-rank"] = dict(order=er, scores=scores(er))
    ab = ablation_jobs().get((v, rep))
    if ab is not None:
        res["gate"]["Ekrank_equal_ablation"] = er == ab["A"][ST]["Ek-rank"]["order"]
    # G-kappa
    t = time.time()
    pk = R / (kW.mean() - 1)
    res["diag"]["p_true"], res["diag"]["p_kappa"] = float(p), float(pk)
    o = gr(live_edges(W, Up, pk), Sp, cands)
    res["arms"]["G-kappa"] = dict(order=o, scores=scores(o)); res["sec"]["G-kappa"] = time.time() - t
    # G-draws
    t = time.time()
    o = gr(live_edges(W, Ub, p), Sb, cands)
    res["arms"]["G-draws"] = dict(order=o, scores=scores(o)); res["sec"]["G-draws"] = time.time() - t
    del W
    # G-worlds: 500 worlds, same 5000 cascades, same candidates as G0 (audit note: Ekb equals Ek up to float order)
    t = time.time()
    Wb, _ = worlds(S, [pars[0]] * M_BIG, np.random.default_rng([v, rep, 13, 7]))
    o = gr(live_edges(Wb, Ub, p), Sb, cands)
    res["arms"]["G-worlds"] = dict(order=o, scores=scores(o)); res["sec"]["G-worlds"] = time.time() - t
    del Wb
    # Ek-rank NUTS (descriptive)
    _, Ekn = worlds(S, pars_for(z, f"p{ST}", "nuts", j), np.random.default_rng([v, rep, 13, si]))
    en = [int(i) for i in np.argsort(-Ekn, kind="stable")[:kmax]]
    res["arms"]["Ek-rank-NUTS"] = dict(order=en, scores=scores(en))
    res["t"] = time.time() - t0
    print(f"v{v} n{n} {res['t']:.0f}s gate={all(res['gate'].values())}", flush=True)
    return res


def pilot_villages():
    vs = sorted(all_villages(), key=lambda v: len(village(v)[0]))
    m = len(vs) // 2
    return vs[:3] + vs[m - 1:m + 2] + vs[-3:]


def run(c, w):
    os.makedirs(OUT, exist_ok=True)
    pp = os.path.join(OUT, f"{c}.jsonl")
    done = {r["v"] for r in map(json.loads, open(pp))} if os.path.exists(pp) else set()
    vs = pilot_villages() if c == "pilot" else all_villages()
    vs = sorted([v for v in vs if v not in done], key=lambda v: -len(village(v)[0]))
    with Pool(w) as pool:
        for r in pool.imap_unordered(job, vs):
            with open(pp, "a") as fh:
                fh.write(json.dumps(r) + "\n")
            if c == "pilot":
                print(json.dumps(dict(v=r["v"], gate=r["gate"], sec=r["sec"], t=r["t"])), flush=True)


def summary():
    rows = [json.loads(l) for l in open(os.path.join(OUT, "jobs.jsonl"))]
    old = old_jobs()
    arms = ["G0", "G-draws", "G-worlds", "G-kappa", "Ek-rank", "Ek-rank-NUTS"]
    rng = np.random.default_rng(0)
    B = rng.integers(0, len(rows), (2000, len(rows)))
    out = dict(n=len(rows), budgets={}, diffs={}, diag={})
    for bi, b in enumerate(BUDGETS):
        tab = {}
        for a in arms:
            x = []
            for r in rows:
                K = str(r["Ks"][bi]); o = old[(r["v"], r["rep"])]
                L0, Lo = o["empty"]["mean"], o["arms"]["oracle"]["scores"][K]["mean"]
                x.append((r["arms"][a]["scores"][K]["mean"] - Lo) / (L0 - Lo))
            tab[a] = np.array(x)
        out["budgets"][f"{int(100 * b)}"] = {a: dict(mean=float(x.mean()), se=float(x[B].mean(1).std())) for a, x in tab.items()}
        out["diffs"][f"{int(100 * b)}"] = {f"{a}-{c}": dict(mean=float((tab[a] - tab[c]).mean()), se=float((tab[a] - tab[c])[B].mean(1).std()))
                                          for a, c in [("G-draws", "G0"), ("G-worlds", "G-draws"), ("G-kappa", "G0"), ("Ek-rank", "G0"),
                                                       ("G-draws", "Ek-rank"), ("G-worlds", "Ek-rank"), ("G-kappa", "Ek-rank"),
                                                       ("Ek-rank-NUTS", "Ek-rank")]}
        if bi == 1:
            T = tab
    d = out["diffs"]["10"]
    best = min(("G-draws", "G-worlds", "G-kappa"), key=lambda a: T[a].mean())
    out["predictions"] = dict(
        GC1=dict(value=d["G-draws-G0"], holds=d["G-draws-G0"]["mean"] <= -0.010),
        GC2=dict(value=d["G-worlds-G-draws"], holds=abs(d["G-worlds-G-draws"]["mean"]) <= 0.005),
        GC3=dict(value=d["G-kappa-G0"], holds=d["G-kappa-G0"]["mean"] <= -0.010),
        GC4=dict(best=best, value=d[f"{best}-Ek-rank"], holds=d[f"{best}-Ek-rank"]["mean"] <= 0.005))
    kr = np.array([r["diag"]["kappa_worlds"] / r["diag"]["kappa_true"] for r in rows])
    out["diag"] = dict(kappa_ratio_median=float(np.median(kr)), p_ratio_median=float(np.median([r["diag"]["p_kappa"] / r["diag"]["p_true"] for r in rows])),
                       gate_all=all(all(r["gate"].values()) for r in rows), t_total=float(sum(r["t"] for r in rows)))
    def dg(r, a):
        A = village(r["v"])[0]; D = A.sum(1); K = r["Ks"][1]; o = old[(r["v"], r["rep"])]["arms"]["oracle"]["order"][:K]
        x = r["arms"][a]["order"][:K]
        return D[x].mean() / D.mean(), len(set(o) & set(x)) / K
    out["descr"] = {a: dict(zip(("deg", "overlap"), np.mean([dg(r, a) for r in rows], 0).round(3).tolist())) for a in arms}
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "summary":
        summary()
    else:
        run(c, int(sys.argv[2]) if len(sys.argv) > 2 else 9)
