"""One-step lookahead interviewing (knowledge gradient) on M3 (ideas/spec-lookahead-2026-12-15.md).
Rounds, per-round joint M3-MAP refit and checkpoint planning as adaptive.py; only the selection rule changes.

Per round k >= 1 and village (selection uses the fits of round k-1):
  posterior: m3.fit_nuts (joint, 4 x (1000 + 1000)) on round k-1's surveys, S draws thinned evenly; W = S lookahead worlds
             (run_budget.worlds with one draw each: observed ties fixed, unseen ties sampled), Ek = posterior-mean expected degree.
  P0: the greedy b10 plan ('mean' objective, candidates = top ncand by Ek, K10 = ceil(0.10 n)) on the W worlds, cascade draws
      NLA with ns seeds from rng [v, rep, 2110, k] (common random numbers for every evaluation in this village-round).
  shortlist C (<= CMAX, deduplicated, filled from the first list): top 10 by Ek; top 5 by SD across worlds of degree;
      top 5 by expected ties into P0 (un-interviewed households only).
  imagined answers: J worlds j (rng [v, rep, 2111, k], the same for every candidate): y_j = W_j[h, .]; only unseen pairs of h differ
      between worlds (seen pairs are the observed ties in every world).
  weights: w_m ~ p(y_j | phi_m)^eta over h's unseen pairs, eta = 1 unless ESS < ESS_MIN, then eta lowered (bisection) to ESS = ESS_MIN.
  replan: row h of every world set to y_j (live edges of h's dyads redrawn from the same uniforms); swap search from P0: for each
      dose in order, try the top TOPSWAP households by updated expected degree, keep the best improving swap; <= 2 passes.
  value(h) = mean_j [L_wj(P0) - L_wj(P*_j)]  (same weights, same worlds, same cascade draws within j).
  picks: top b by value, ties broken by Ek.
Cascade evaluation is batched (one connected_components call over all draws stacked block-diagonally); it equals
common.cascade_sizes exactly (pilot gate).

python lookahead.py rounds <rep> <workers> [rule]    rule = lookahead (default) | hub-first (reproduction gate: adaptive.py's selection)
python lookahead.py pilot <workers>                  selection only, 3 villages x round 1, replicated to <workers> concurrent tasks
python lookahead.py jobs [workers]                   checkpoint jobs (adaptive.job's MAP-pooled planner) -> jobs.jsonl
python lookahead.py summary"""
import os, sys, json, time
from multiprocessing import get_context
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "cascade"))
from adaptive import TARGETS, CHECK, size, mpars, plan_inputs, greedy_stop, fit_map_g, OUT as AD_OUT, R  # noqa: E402
from m3 import fit_nuts, Bfull  # noqa: E402
from run_budget import worlds, draws, NPLAN, NSCORE, BUDGETS  # noqa: E402
from survey_share import SSurvey  # noqa: E402
from common import live_edges, cascade_sizes, greedy  # noqa: E402
from vmodel import village  # noqa: E402
from run3 import all_villages  # noqa: E402
from scipy.sparse import csr_matrix  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402

OUT = os.path.join(HERE, "results", "lookahead")
DEFAULT = dict(S=50, J=10, CMAX=20, NLA=NPLAN, TOPSWAP=40, PASSES=2, ESS_MIN=10.0, NTOP=10, NSD=5, NP0=5)


def cfg():
    p = os.path.join(OUT, "config.json")
    c = dict(DEFAULT)
    if os.path.exists(p):
        c.update(json.load(open(p)))
    return c


# ---------------- batched cascade evaluation ----------------
class Batch:
    """All R cascade draws as one block-diagonal graph. Draw r uses world r % W (as common.live_edges)."""
    def __init__(self, LE, n, Sd):
        self.R, self.n = len(LE), n
        off = np.arange(self.R) * n
        self.I = np.concatenate([i + off[r] for r, (i, j) in enumerate(LE)]).astype(np.int64)
        self.J = np.concatenate([j + off[r] for r, (i, j) in enumerate(LE)]).astype(np.int64)
        self.sg = (Sd + off[:, None]).ravel()

    def sizes(self, removed, I=None, J=None):
        I = self.I if I is None else I
        J = self.J if J is None else J
        n, R = self.n, self.R
        keep = np.ones(n, bool); keep[list(removed)] = False
        kg = np.tile(keep, R)
        m = kg[I] & kg[J]
        G = csr_matrix((np.ones(int(m.sum())), (I[m], J[m])), shape=(R * n, R * n))
        nc, lab = connected_components(G, directed=False)
        sg = self.sg[kg[self.sg]]
        seeded = np.zeros(nc, bool); seeded[lab[sg]] = True
        return (seeded[lab] & kg).reshape(R, n).sum(1).astype(float)

    def with_row(self, h, y, U, dh, p):
        """Edge arrays with h's dyads replaced: live iff y_i = 1 and U[r, dyad(h, i)] < p (a single tie, as 1-(1-p)^1)."""
        keep = ((self.I % self.n) != h) & ((self.J % self.n) != h)
        others = np.flatnonzero(np.arange(self.n) != h)
        live = (U[:, dh[others]] < p) & (y[others] > 0)[None, :]
        r, c = np.nonzero(live)
        return np.r_[self.I[keep], r * self.n + h], np.r_[self.J[keep], r * self.n + others[c]]


def batch_greedy(B, cands, kmax, wr=None):
    """common.greedy(objective='mean') on Batch B; wr: optional per-draw weights (mean if None). Returns the order."""
    chosen = []
    for _ in range(kmax):
        best, bv = None, np.inf
        for c in cands:
            if c in chosen:
                continue
            s = B.sizes(chosen + [c])
            v = float(np.mean(s)) if wr is None else float(s @ wr)
            if v < bv:
                best, bv = c, v
        chosen = chosen + [best]
    return chosen


# ---------------- selection ----------------
def pair_index(n):
    iu = np.triu_indices(n, 1)
    D = -np.ones((n, n), np.int64); D[iu] = np.arange(len(iu[0])); D = np.maximum(D, D.T)
    return D


def ess(w):
    return 1.0 / float(np.sum(w ** 2))


def temper(ll, emin):
    """Weights proportional to exp(eta ll), eta = 1 or lowered so that ESS = emin."""
    def w_of(eta):
        a = eta * ll; a = a - a.max(); w = np.exp(a); return w / w.sum()
    w = w_of(1.0)
    if ess(w) >= emin:
        return w, 1.0, ess(w)
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if ess(w_of(mid)) >= emin:
            lo = mid
        else:
            hi = mid
    w = w_of(lo)
    return w, lo, ess(w)


def select_la(args):
    v, j, rep, k, seen, pars, c = args
    t0 = time.time()
    A, n, p, ns, kmax, ncand = plan_inputs(v, rep)
    b = size(TARGETS[k], n) - len(seen)
    sset = set(seen)
    S = SSurvey(v, rep, None, seen=seen)
    Wn = len(pars)
    W, Ek = worlds(S, pars, np.random.default_rng([v, rep, 2112, k]))
    # pair probabilities per draw (for the imagined-answer likelihood)
    P = np.array([-np.expm1(-np.exp(S.eta_pairs(al, be, Bf))) for al, be, Bf in pars])        # (Wn, npairs)
    D = pair_index(n)
    U, Sd = draws(n, c["NLA"], ns, np.random.default_rng([v, rep, 2110, k]))
    LE = live_edges(W, U, p)
    Bt = Batch(LE, n, Sd)
    K10 = int(np.ceil(0.10 * n))
    cands = [int(i) for i in np.argsort(-Ek)[:ncand]]
    P0 = batch_greedy(Bt, cands, K10)
    deg = W.sum(2)                                                        # (Wn, n) degree per world
    un = [i for i in range(n) if i not in sset]
    top = [i for i in np.argsort(-Ek, kind="stable") if i in set(un)]
    sdv = deg.std(0)
    sdl = [i for i in np.argsort(-sdv, kind="stable") if i in set(un)]
    tp0 = W[:, :, P0].sum(2).mean(0)                                      # expected ties into P0
    tpl = [i for i in np.argsort(-tp0, kind="stable") if i in set(un)]
    C = []
    for i in top[:c["NTOP"]] + sdl[:c["NSD"]] + tpl[:c["NP0"]]:          # the three lists, deduplicated
        if int(i) not in C:
            C.append(int(i))
    for i in top:                                                          # filled from the first list
        if len(C) >= c["CMAX"]:
            break
        if i not in C:
            C.append(int(i))
    C = C[:c["CMAX"]]
    js = np.random.default_rng([v, rep, 2111, k]).choice(Wn, c["J"], replace=False)
    rdraw = np.arange(Bt.R) % Wn
    per = Bt.R / Wn
    table = []
    for h in C:
        dh = D[h]
        others = np.flatnonzero(np.arange(n) != h)
        unseen = ~S.sp[dh[others]]                                         # h's pairs not observed
        Ph = P[:, dh[others]]                                              # (Wn, n-1)
        vals, etas, esss = [], [], []
        for jj in js:
            y = W[jj, h].copy()
            yo = y[others]
            ll = (np.where(yo[None, :] > 0, np.log(Ph), np.log1p(-Ph)) * unseen[None, :]).sum(1)
            w, eta, e = temper(ll, c["ESS_MIN"])
            wr = w[rdraw] / per; wr = wr / wr.sum()                         # per-draw weights, sum to 1
            I2, J2 = Bt.with_row(h, y, U, dh, p)
            L = lambda plan: float(Bt.sizes(plan, I2, J2) @ wr)
            dupd = deg - W[:, h, :] + y[None, :]; dupd[:, h] = y.sum()
            ek = w @ dupd
            order = [int(i) for i in np.argsort(-ek, kind="stable")][:c["TOPSWAP"]]
            Pc = list(P0); best = L(Pc); base = best
            for _ in range(c["PASSES"]):
                improved = False
                for d in range(len(Pc)):
                    bv, bc = best, None
                    for cand in order:
                        if cand in Pc:
                            continue
                        Q = list(Pc); Q[d] = cand
                        val = L(Q)
                        if val < bv - 1e-12:
                            bv, bc = val, cand
                    if bc is not None:
                        Pc[d] = bc; best = bv; improved = True
                if not improved:
                    break
            vals.append(base - best); etas.append(eta); esss.append(e)
        table.append(dict(h=int(h), value=float(np.mean(vals)), Ek=float(Ek[h]), eta=float(np.mean(etas)), eta_min=float(np.min(etas)),
                          ess=float(np.mean(esss)), ties_P0=float(tp0[h])))
    ranked = sorted(table, key=lambda x: (-x["value"], -x["Ek"]))
    new = [x["h"] for x in ranked[:b]]
    if len(new) < b:                                                       # shortlist smaller than b (not expected): fill by Ek
        new += [i for i in top if i not in new][:b - len(new)]
    assert len(new) == b and len(set(new)) == b and not (set(new) & sset), (v, k)
    return dict(v=v, k=k, new=new, P0=P0, C=C, table=table, sec=time.time() - t0, n=n)


def select_hub(args):
    """adaptive.select for hub-first (MAP fit of round k-1, rng [v, rep, 14, 1, k]); reproduction gate only."""
    v, j, rep, k, seen, fit = args
    A, n, p, ns, kmax, ncand = plan_inputs(v, rep)
    b = size(TARGETS[k], n) - len(seen)
    sset = set(seen)
    S = SSurvey(v, rep, None, seen=seen)
    W, Ek = worlds(S, mpars(fit, j), np.random.default_rng([v, rep, 14, 1, k]))
    new = [int(i) for i in np.argsort(-Ek, kind="stable") if i not in sset][:b]
    return dict(v=v, k=k, new=new, sec=0.0, n=n)


# ---------------- rounds ----------------
def thin(s, Sn):
    flat = {q: x.reshape(-1, *x.shape[2:]) for q, x in s.items()}
    idx = np.linspace(0, len(flat["mu"]) - 1, Sn).astype(int)
    return {q: x[idx] for q, x in flat.items()}


def run_rounds(rep, workers, rule="lookahead"):
    os.makedirs(OUT, exist_ok=True)
    tag = "" if rule == "lookahead" else "_hubgate"
    pool = get_context("fork").Pool(workers)              # fork before JAX starts in this process
    c = cfg()
    vs = all_villages()
    seen = {v: [int(i) for i in np.flatnonzero(SSurvey(v, rep, 0.05).seen)] for v in vs}
    js = dict(rep=rep, rule=rule, cfg=c, fits={}, fit_sec={}, sel_sec={}, added={})
    save = {}
    selp = os.path.join(OUT, f"sel{tag}_rep{rep}.jsonl")
    if os.path.exists(selp):
        os.remove(selp)
    for k in range(0, len(TARGETS)):
        if k > 0:
            t = time.time()
            if rule == "lookahead":
                tasks = [(v, j, rep, k, seen[v], [(float(post["alpha"][m, j]), post["beta"][m], Bfull(post["Bfree"][m])) for m in range(c["S"])], c)
                         for j, v in enumerate(vs)]
                fn = select_la
            else:
                tasks = [(v, j, rep, k, seen[v], fit) for j, v in enumerate(vs)]
                fn = select_hub
            tasks.sort(key=lambda a: -len(village(a[0])[0]))
            out = {}
            for r in pool.imap_unordered(fn, tasks):
                out[r["v"]] = r
                with open(selp, "a") as fh:
                    fh.write(json.dumps(r) + "\n")
            for v in vs:
                js["added"][f"{v}|{k}"] = out[v]["new"]
                seen[v] = seen[v] + out[v]["new"]
            js["sel_sec"][f"r{k}"] = dict(wall=time.time() - t, cpu=float(sum(x["sec"] for x in out.values())))
        svs = [SSurvey(v, rep, None, seen=seen[v]) for v in vs]
        t = time.time()
        fit, _, info = fit_map_g(svs)
        js["fits"][f"map_r{k}"] = dict(info, mu=float(fit["mu"]))
        for q, val in fit.items():
            save[f"r{k}|{q}"] = val
        if rule == "lookahead" and k < len(TARGETS) - 1:
            s, div = fit_nuts(svs, seed=3000 + 100 * rep + k)
            post = thin(s, c["S"])
            js["fits"][f"nuts_r{k}"] = dict(divergences=div)
            for q, val in post.items():
                save[f"nuts_r{k}|{q}"] = val
        js["fit_sec"][f"r{k}"] = time.time() - t
        print(rule, rep, f"r{k}", json.dumps(js["fits"].get(f"map_r{k}")), js["fits"].get(f"nuts_r{k}"), js["sel_sec"].get(f"r{k}"),
              f"fit {js['fit_sec'][f'r{k}']:.0f}s", flush=True)
        js["seen"] = {str(v): seen[v] for v in vs}
        np.savez_compressed(os.path.join(OUT, f"fits{tag}_rep{rep}.npz"), villages=np.array(vs), **save)
        json.dump(js, open(os.path.join(OUT, f"fits{tag}_rep{rep}.json"), "w"))
    js["done"] = True
    json.dump(js, open(os.path.join(OUT, f"fits{tag}_rep{rep}.json"), "w"))
    pool.close()
    print("rounds done", rule, rep, flush=True)


# ---------------- checkpoint jobs (adaptive.job, MAP-pooled arm) ----------------
def job(args):
    v, rep, tag = args[0], args[1], (args[2] if len(args) > 2 else "")
    t0 = time.time()
    z = np.load(os.path.join(OUT, f"fits{tag}_rep{rep}.npz"))
    js = json.load(open(os.path.join(OUT, f"fits{tag}_rep{rep}.json")))
    vs = list(z["villages"]); j = vs.index(v)
    A, n, p, ns, kmax, ncand = plan_inputs(v, rep)
    thr = 0.25 * n
    Ks = [int(np.ceil(bb * n)) for bb in BUDGETS]
    Up, Sp = draws(n, NPLAN, ns, np.random.default_rng([v, rep, int(10 * R), 1]))
    Us, Ss = draws(n, NSCORE, ns, np.random.default_rng([v, rep, int(10 * R), 2]))
    LEt = live_edges(A[None].astype(float), Us, p)
    sc = lambda St: (lambda x: dict(mean=float(x.mean()), bad=float(np.mean(x > thr))))(cascade_sizes(LEt, Ss, n, St))
    assert js.get("done"), "rounds unfinished"
    full = js["seen"][str(v)]
    assert len(full) == size(TARGETS[-1], n)
    res = dict(v=v, rep=rep, n=n, Ks=Ks, cp={}, empty=sc([]))
    for k, (lab, wt) in CHECK.items():
        seen = full[:size(TARGETS[k], n)]
        S = SSurvey(v, rep, None, seen=seen)
        fit = {q: z[f"r{k}|{q}"] for q in ("alpha", "mu", "beta", "Bfree")}
        W, Ek = worlds(S, mpars(fit, j), np.random.default_rng([v, rep, 13, wt]))
        o = greedy_stop(live_edges(W, Up, p), Sp, n, [int(i) for i in np.argsort(-Ek)[:ncand]], kmax)
        res["cp"][lab] = dict(seen=seen, order=[int(i) for i in o], scores={str(K): sc(o[:K]) for K in Ks})
    res["t"] = time.time() - t0
    print(f"v{v} rep{rep}{tag} {res['t']:.0f}s", flush=True)
    return res


# ---------------- pilot ----------------
def pilot(workers):
    """Round-1 selection for 3 villages (smallest, median, largest), replicated to <workers> concurrent tasks; seconds and gates only.
    Uses the round-0 NUTS fit from fits_rep0 (run `rounds 0` to r0 first) or fits a fresh one."""
    import pickle
    c = cfg()
    vs = all_villages()
    by = sorted(vs, key=lambda v: len(village(v)[0]))
    pv = [by[0], by[len(by) // 2], by[-1]]
    pp = os.path.join(OUT, "pilot_post_rep0.pkl")
    if not os.path.exists(pp):
        raise SystemExit("run `lookahead.py pilotfit` first")
    post = pickle.load(open(pp, "rb"))
    seen = {v: [int(i) for i in np.flatnonzero(SSurvey(v, 0, 0.05).seen)] for v in pv}
    tasks = []
    for r in range(workers):
        v = pv[r % 3]; j = vs.index(v)
        tasks.append((v, j, 0, 1, seen[v], [(float(post["alpha"][m, j]), post["beta"][m], Bfull(post["Bfree"][m])) for m in range(c["S"])], c))
    t = time.time()
    with get_context("fork").Pool(workers) as pool:
        res = pool.map(select_la, tasks)
    out = dict(cfg=c, wall=time.time() - t, per=[dict(v=x["v"], n=x["n"], sec=x["sec"], C=len(x["C"]), b=len(x["new"]),
                                                       eta_min=min(y["eta_min"] for y in x["table"])) for x in res])
    # gate: batched evaluator and batch_greedy equal common.cascade_sizes / common.greedy on one village (largest)
    v = pv[-1]; j = vs.index(v)
    A, n, p, ns, kmax, ncand = plan_inputs(v, 0)
    S = SSurvey(v, 0, None, seen=seen[v])
    pars = [(float(post["alpha"][m, j]), post["beta"][m], Bfull(post["Bfree"][m])) for m in range(c["S"])]
    W, Ek = worlds(S, pars, np.random.default_rng([v, 0, 2112, 1]))
    U, Sd = draws(n, 200, ns, np.random.default_rng(7))
    LE = live_edges(W, U, p); Bt = Batch(LE, n, Sd)
    cand = [int(i) for i in np.argsort(-Ek)[:ncand]]
    rem = cand[:5]
    out["gate_batch_equals_loop"] = bool(np.array_equal(Bt.sizes(rem), cascade_sizes(LE, Sd, n, rem)))
    K = int(np.ceil(0.10 * n))
    out["gate_batch_greedy_equals_greedy"] = batch_greedy(Bt, cand, K) == [int(i) for i in greedy(LE, Sd, n, cand, K, 0.25 * n, "mean")[-1]]
    # gate: with_row equals live_edges on worlds with row h overwritten
    h = [i for i in range(n) if i not in set(seen[v])][0]; y = W[3, h].copy()
    W2 = W.copy(); W2[:, h, :] = y; W2[:, :, h] = y
    D = pair_index(n)
    I2, J2 = Bt.with_row(h, y, U, D[h], p)
    out["gate_with_row_equals_rebuild"] = bool(np.array_equal(Bt.sizes(rem, I2, J2), cascade_sizes(live_edges(W2, U, p), Sd, n, rem)))
    json.dump(out, open(os.path.join(OUT, "pilot.json"), "w"), indent=1)
    print(json.dumps(out), flush=True)


def pilotfit():
    """Round-0 NUTS fit for rep 0 (as run_rounds would make it), saved for the pilot; also times it."""
    import pickle
    os.makedirs(OUT, exist_ok=True)
    c = cfg()
    vs = all_villages()
    svs = [SSurvey(v, 0, 0.05) for v in vs]
    t = time.time()
    s, div = fit_nuts(svs, seed=3000)
    post = thin(s, c["S"])
    pickle.dump(post, open(os.path.join(OUT, "pilot_post_rep0.pkl"), "wb"))
    print(json.dumps(dict(nuts_sec=time.time() - t, divergences=div)), flush=True)


# ---------------- summary ----------------
def summary():
    from summ_budget import vboot
    assert os.path.exists(os.path.join(OUT, "prereg.json"))
    rows = {(r["v"], r["rep"]): r for r in map(json.loads, open(os.path.join(OUT, "jobs.jsonl")))}
    ad = {(r["v"], r["rep"]): r for r in map(json.loads, open(os.path.join(AD_OUT, "jobs.jsonl")))}
    keys = sorted(rows)
    base = [dict(v=v, rep=rep) for v, rep in keys]

    def reg(x, who, cp, bi):
        a = ad[(x["v"], x["rep"])]
        K = str(a["Ks"][bi]); lo = a["oracle"]["scores"][K]["mean"]; den = a["empty"]["mean"] - lo
        if den <= 0:
            return None
        L = rows[(x["v"], x["rep"])]["cp"][cp]["scores"][K]["mean"] if who == "LA" else a["cp"][cp][who]["MAP-pooled"]["scores"][K]["mean"]
        return (L - lo) / den
    sub = lambda a, b: None if a is None or b is None else a - b
    mci = lambda f: (lambda vals: dict(mean=float(np.mean(vals)), se=vboot(base, f), n=len(vals)))([y for y in map(f, base) if y is not None])
    out = dict(n_rows=len(rows), regret={}, diff={}, gate={})
    out["gate"]["empty_equals_adaptive"] = int(sum(abs(rows[k]["empty"]["mean"] - ad[k]["empty"]["mean"]) > 1e-12 for k in keys))
    for bi, b in enumerate((5, 10, 15)):
        for cp in ("10", "15", "20"):
            for who in ("LA", "random", "hub-first"):
                out["regret"][f"b{b}|{cp}|{who}"] = mci(lambda x, w=who, c=cp, i=bi: reg(x, w, c, i))
            for who in ("random", "hub-first"):
                out["diff"][f"b{b}|{cp}|{who}-LA"] = mci(lambda x, w=who, c=cp, i=bi: sub(reg(x, w, c, i), reg(x, "LA", c, i)))
    verd = lambda d: "SUPPORTED" if d["mean"] > 2 * d["se"] else ("MIXED" if d["mean"] > 0 else "NOT SUPPORTED")
    V = {}
    d = out["diff"]["b10|20|hub-first-LA"]; V["L1"] = dict(diff=d, verdict=verd(d))
    ds = {cp: out["diff"][f"b10|{cp}|random-LA"] for cp in ("10", "15", "20")}
    vs_ = [verd(x) for x in ds.values()]
    V["L2"] = dict(diffs=ds, verdict="SUPPORTED" if all(x == "SUPPORTED" for x in vs_) else ("NOT SUPPORTED" if any(x == "NOT SUPPORTED" for x in vs_) else "MIXED"))
    d = out["diff"]["b5|10|hub-first-LA"]; V["L3"] = dict(diff=d, verdict=verd(d))
    # L4 (report only)
    ov, tie, etas, esss, vp, vn = [], [], [], [], [], []
    for rep in sorted({r for _, r in keys}):
        for line in open(os.path.join(OUT, f"sel_rep{rep}.jsonl")):
            r = json.loads(line)
            pk = set(r["new"])
            for x in r["table"]:
                etas.append(x["eta"]); esss.append(x["ess"])
                (vp if x["h"] in pk else vn).append(x["value"])
                if x["h"] in pk:
                    tie.append(x["ties_P0"])
    for (v, rep) in keys:
        a = set(rows[(v, rep)]["cp"]["20"]["seen"]); h = set(ad[(v, rep)]["cp"]["20"]["hub-first"]["seen"])
        n5 = int(SSurvey(v, rep, 0.05).seen.sum())
        ov.append((len(a & h) - n5) / max(1, len(a) - n5))
    allv = np.array(vp + vn)
    V["L4"] = dict(overlap_added_vs_hub=float(np.mean(ov)), picks_ties_P0_mean=float(np.mean(tie)), picks_ties_P0_share_ge_0p5=float(np.mean(np.array(tie) >= 0.5)),
                   picks_ties_P0_share_gt_0=float(np.mean(np.array(tie) > 0)), share_zero_value_candidates=float(np.mean(allv <= 0)),
                   share_zero_value_picks=float(np.mean(np.array(vp) <= 0)),
                   eta_mean=float(np.mean(etas)), ess_mean=float(np.mean(esss)), value_picks=float(np.mean(vp)), value_nonpicks=float(np.mean(vn)))
    out["predictions"] = V
    out["verdicts"] = {k: x["verdict"] for k, x in V.items() if "verdict" in x}
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    for blk in ("regret", "diff"):
        for k, x in out[blk].items():
            print(blk, k, f"{x['mean']:.3f} ({x['se']:.3f}) n{x['n']}")
    print(json.dumps(V["L4"]), out["verdicts"], out["gate"])


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    c = sys.argv[1]
    if c == "rounds":
        run_rounds(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "lookahead")
    elif c == "pilotfit":
        pilotfit()
    elif c == "pilot":
        pilot(int(sys.argv[2]))
    elif c == "summary":
        summary()
    elif c == "jobs":
        w = int(sys.argv[2]) if len(sys.argv) > 2 else 8
        tag = sys.argv[3] if len(sys.argv) > 3 else ""
        pp = os.path.join(OUT, f"jobs{tag}.jsonl")
        done = {(r["v"], r["rep"]) for r in map(json.loads, open(pp))} if os.path.exists(pp) else set()
        reps = (0,) if tag else tuple(sorted({int(f[len("fits_rep"):-len(".json")]) for f in os.listdir(OUT) if f.startswith("fits_rep") and f.endswith(".json")}))
        jobs = sorted([(v, rep, tag) for rep in reps for v in all_villages() if (v, rep) not in done], key=lambda x: -len(village(x[0])[0]))
        with get_context("fork").Pool(w) as pool:
            for r in pool.imap_unordered(job, jobs):
                with open(pp, "a") as fh:
                    fh.write(json.dumps(r) + "\n")
        with open(os.path.join(OUT, f"jobs{tag}.log"), "a") as fh:
            fh.write("finished\n")
