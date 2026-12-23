"""GNN sociability on the household network (ideas/spec-household-gnn-2026-12-11.md).
python household_gnn.py gradcheck         jax gradient vs central finite differences on one village (gate)
python household_gnn.py fit [workers]     per (share, rep): gnn0 / gnn2 fits on re-survey episodes (s_w grid x 3 inits),
                                          s_w chosen on validation episodes; m3 / m3_theta refits on the re-survey test S' surveys
                                          -> results/household_gnn/fits.*  (prints chosen s_w, gradient norms, gates only)
python household_gnn.py pilot [workers]   9 largest villages x reps 0-1, gates + seconds only -> pilot.jsonl
python household_gnn.py jobs [workers]    68 villages x reps 0-1 -> jobs.jsonl
python household_gnn.py summary           -> summary.json / summary.txt (opens test log-likelihoods and regret)
Survey, oracle, L(empty), random as household_nn.py; m3, m3_theta, scaled, observed orders reused from household_nn (gated)."""
import os, sys, re, json, time
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
from multiprocessing import get_context
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import household_nn as hn  # noqa: E402
from household_nn import SSurvey, PAIRS, FREE, Bfull, NSCORE, BUDGETS, draws, live_edges, cascade_sizes, village, kappa, all_villages  # noqa: E402

OUT = os.path.join(HERE, "results", "household_gnn")
HNN = hn.OUT
SHARES, REPS, R = hn.SHARES, hn.REPS, hn.R
SW = [0.3, 1.0, 3.0]
INITS = [0, 1, 2]
HID = 16
MAXIT = 50000
RHO = 0.3
KTR, KVAL = 20, 5
TAG_TR, TAG_VAL, TAG_TEST = 2071, 2072, 2073
ARMS_NEW = ["gnn2", "gnn0"]
NB = len(FREE)
st, tg = hn.st, hn.tg


# ---------------- graphs ----------------
def drop_set(base, seed):
    """D: ceil(rho |B|) (at least 1) members of the base survey B (boolean mask), chosen by permutation [seed] of B's sorted indices."""
    Sidx = np.flatnonzero(base)
    nd = max(1, int(np.ceil(RHO * len(Sidx) - 1e-9)))
    return Sidx[np.random.default_rng(seed).permutation(len(Sidx))[:nd]]


def graph(S, X, seen, D=None, base=None):
    """One village graph as if `seen` had been interviewed. Edges and targets come from the real survey's observed
    matrix S.AS only. Targets: pairs (upper triangle) with neither endpoint in `seen` and at least one in D.
    base: the survey the episode is drawn from (default the real survey); every edge and target must be observed under it."""
    n = S.n
    base = S.seen if base is None else base
    Ob = base[:, None] | base[None, :]; np.fill_diagonal(Ob, False)
    assert not (Ob & ~S.O).any()
    O = seen[:, None] | seen[None, :]; np.fill_diagonal(O, False)
    assert not (O & ~Ob).any()                                    # masking: the episode only sees pairs its base survey saw
    AS = np.where(O, S.AS, 0)
    deg = AS.sum(1).astype(float); k = int(seen.sum())
    scl = np.where(seen, deg, deg * (n - 1) / max(k, 1))
    raw = np.column_stack([seen.astype(float), np.log1p(deg), np.log1p(scl)])
    src, dst = np.nonzero(AS)
    g = dict(n=n, x=X["x"], raw=raw, src=src, dst=dst, deg=deg, c=S.c)
    i, j = S.iu
    if D is not None:
        inD = np.zeros(n, bool); inD[D] = True
        assert base[D].all() and not seen[D].any()
        t = ~seen[i] & ~seen[j] & (inD[i] | inD[j])
        assert Ob[i[t], j[t]].all() and not (seen[i[t]] | seen[j[t]]).any()   # masking check
        g.update(ti=i[t], tj=j[t], cp=S.cp[t], y=S.A[i[t], j[t]].astype(float))
    else:                                                          # planning: hidden pairs (both endpoints outside the survey)
        t = ~seen[i] & ~seen[j]
        g.update(ti=i[t], tj=j[t], cp=S.cp[t])
    return g


def base_seen(S, v, rep, base_tag):
    """Base survey for a pipeline: all of S (None), or S minus the mask drop_set(S, [v, rep, base_tag]) (2072 = D_val, 2073 = D_test)."""
    b = S.seen.copy()
    if base_tag is not None:
        b[drop_set(S.seen, [v, rep, base_tag])] = False
    return b


def episodes(s, rep, base_tag, vs, K=KTR):
    """Training graphs: episodes k = 1..K (seed [v, rep, 2071, k]) drawn from the base survey (Amendment 1 nested pipelines)."""
    X = hn.nn_inputs(vs); out = []
    for jv, v in enumerate(vs):
        S = SSurvey(v, rep, s); B = base_seen(S, v, rep, base_tag)
        for k in range(1, K + 1):
            D = drop_set(B, [v, rep, TAG_TR, k])
            seen = B.copy(); seen[D] = False
            g = graph(S, X[v], seen, D, base=B); g["jv"] = jv; g["k"] = k
            out.append(g)
    return out


def mask_graphs(s, rep, tag, vs):
    """Scoring graphs: the single mask D = drop_set(S, [v, rep, tag]) of the real survey; graph seen = S \\ D, targets = D's."""
    X = hn.nn_inputs(vs); out = []
    for jv, v in enumerate(vs):
        S = SSurvey(v, rep, s); D = drop_set(S.seen, [v, rep, tag])
        seen = S.seen.copy(); seen[D] = False
        g = graph(S, X[v], seen, D); g["jv"] = jv; out.append(g)
    return out


def planning_graphs(s, rep, vs):
    X = hn.nn_inputs(vs); out = []
    for jv, v in enumerate(vs):
        S = SSurvey(v, rep, s); g = graph(S, X[v], S.seen.copy()); g["jv"] = jv; out.append(g)
    return out


def std_consts(s, rep, vs):
    """Mean / sd of (interviewed flag, log1p observed degree, log1p scaled count) over all nodes of the real-survey graphs."""
    r = np.vstack([g["raw"] for g in planning_graphs(s, rep, vs)])
    return r.mean(0), r.std(0)


def batch(gs, mu, sd):
    """Concatenate graphs into one node array (global node index) with edge and target lists."""
    off = np.r_[0, np.cumsum([g["n"] for g in gs])]
    cat = lambda f: np.concatenate([f(g, o) for g, o in zip(gs, off[:-1])])
    b = dict(F=np.vstack([np.column_stack([g["x"], (g["raw"] - mu) / sd]) for g in gs]),
             src=cat(lambda g, o: g["src"] + o), dst=cat(lambda g, o: g["dst"] + o),
             deg=np.concatenate([g["deg"] for g in gs]),
             ti=cat(lambda g, o: g["ti"] + o), tj=cat(lambda g, o: g["tj"] + o), cp=cat(lambda g, o: g["cp"]),
             vi=cat(lambda g, o: np.full(len(g["ti"]), g["jv"])), N=int(off[-1]), off=off)
    if "y" in gs[0]:
        b["y"] = cat(lambda g, o: g["y"])
    return b


# ---------------- network ----------------
DF = 3 + hn.G + 3


def shapes(arch):
    if arch == "gnn2":
        return [("W1s", (DF, HID)), ("W1n", (DF, HID)), ("b1", (HID,)), ("W2s", (HID, HID)), ("W2n", (HID, HID)), ("b2", (HID,)), ("w3", (HID,))]
    return [("W1s", (DF, HID)), ("b1", (HID,)), ("W2s", (HID, HID)), ("b2", (HID,)), ("w3", (HID,))]


def nsize(arch):
    return sum(int(np.prod(s)) for _, s in shapes(arch))


def unpack(w, arch):
    out, k = {}, 0
    for nm, s in shapes(arch):
        m = int(np.prod(s)); out[nm] = w[k:k + m].reshape(s); k += m
    return out


def net_init(arch, seed):
    """Hidden weights ~ N(0, 1/fan_in) (fan_in counts self + neighbour inputs), biases 0.1 N(0,1), head 0 (seed [seed, 2074])."""
    rng = np.random.default_rng([seed, 2074]); m = 2 if arch == "gnn2" else 1; p = {}
    for nm, s in shapes(arch):
        if nm == "w3":
            p[nm] = np.zeros(s)
        elif nm.startswith("b"):
            p[nm] = 0.1 * rng.normal(0, 1, s)
        else:
            p[nm] = rng.normal(0, 1 / np.sqrt(m * s[0]), s)
    return np.concatenate([p[nm].ravel() for nm, _ in shapes(arch)])


def soc(p, arch, F, src, dst, deg, N, xp):
    """Scalar sociability s_i. gnn2: h <- tanh(h W_s + mean_nbr(h) W_n + b), twice; gnn0: the same without W_n."""
    if xp is np:
        def mean_nbr(h):
            a = np.zeros((N, h.shape[1])); np.add.at(a, dst, h[src]); return a / np.maximum(deg, 1)[:, None]
    else:
        import jax
        def mean_nbr(h):
            return jax.ops.segment_sum(h[src], dst, num_segments=N) / xp.maximum(deg, 1)[:, None]
    h = F
    for L in ("1", "2"):
        z = h @ p[f"W{L}s"] + p[f"b{L}"]
        if arch == "gnn2":
            z = z + mean_nbr(h) @ p[f"W{L}n"]
        h = xp.tanh(z)
    return h @ p["w3"]


def make_obj(b, arch, sw, V):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    d = {k: jnp.asarray(b[k]) for k in ("F", "src", "dst", "deg", "ti", "tj", "cp", "vi", "y")}
    free = jnp.array(FREE); N = b["N"]

    def nlp(w):
        alpha, mu, bf, nw = w[:V], w[V], w[V + 1:V + 1 + NB], w[V + 1 + NB:]
        s = soc(unpack(nw, arch), arch, d["F"], d["src"], d["dst"], d["deg"], N, jnp)
        B = jnp.zeros(len(PAIRS)).at[free].set(bf)
        lam = jnp.exp(alpha[d["vi"]] + s[d["ti"]] + s[d["tj"]] + B[d["cp"]])
        ll = jnp.sum(d["y"] * jnp.log(-jnp.expm1(-lam)) - (1 - d["y"]) * lam)
        lp = -0.5 * jnp.sum((alpha - mu) ** 2) - 0.5 * mu ** 2 - 0.5 * jnp.sum(bf ** 2) - 0.5 * jnp.sum(nw ** 2) / sw ** 2
        return -(ll + lp)
    return jax.jit(jax.value_and_grad(nlp)), jax.jit(nlp)


def w_start(arch, seed, V):
    return np.r_[np.full(V, -2.3), -2.3, np.zeros(NB), net_init(arch, seed)]


TIGHT = dict(ftol=1e-13, gtol=1e-6)        # Amendment 1 convergence comparison
ALL_TIGHT = os.environ.get("GNN_TIGHT") == "1"   # set only if the pilot comparison requires tight fits everywhere


def fit(b, arch, sw, V, w0, tight=False, at=None):
    """at: also return the iterate after `at` iterations (Amendment 3 pass-through check), as rec['x']."""
    from scipy.optimize import minimize
    import jax.numpy as jnp
    f, _ = make_obj(b, arch, sw, V)
    opt = dict(maxiter=MAXIT, maxfun=MAXIT, **(TIGHT if (tight or ALL_TIGHT) else {}))   # Amendment 2: maxfun = maxiter
    rec, cnt = {}, [0]

    def cb(xk):
        cnt[0] += 1
        if cnt[0] == at:
            rec["x"] = np.array(xk, copy=True)
    r = minimize(lambda w: tuple(np.asarray(t, float) for t in f(jnp.asarray(w))), w0, jac=True, method="L-BFGS-B", options=opt,
                 callback=cb if at else None)
    g = np.asarray(f(jnp.asarray(r.x))[1])
    if at:
        rec["fun"] = float(f(jnp.asarray(rec["x"]))[0]) if "x" in rec else None
        rec["n_callbacks"] = cnt[0]
    if at:
        return r.x, dict(success=bool(r.success), nit=int(r.nit), fun=float(r.fun), gnorm=float(np.linalg.norm(g)), gmax=float(np.abs(g).max()), msg=str(r.message)), rec
    return r.x, dict(success=bool(r.success), nit=int(r.nit), fun=float(r.fun), gnorm=float(np.linalg.norm(g)), gmax=float(np.abs(g).max()), msg=str(r.message))


def predict(b, arch, w, V):
    """(eta on b's targets, s_i per node) in numpy."""
    alpha, bf, nw = w[:V], w[V + 1:V + 1 + NB], w[V + 1 + NB:]
    s = soc(unpack(nw, arch), arch, b["F"], b["src"], b["dst"], b["deg"], b["N"], np)
    return alpha[b["vi"]] + s[b["ti"]] + s[b["tj"]] + Bfull(bf)[b["cp"]], s


def ll_eta(eta, y):
    lam = np.exp(eta); return float(np.sum(y * np.log(-np.expm1(-lam)) - (1 - y) * lam))


# ---------------- gradient check ----------------
def gradcheck():
    import jax.numpy as jnp
    vs = all_villages(); s, rep = 0.10, 0; mu, sd = std_consts(s, rep, vs)
    v0 = pilot_vs()[0]; jv = vs.index(v0)
    gs = [g for g in episodes(s, rep, None, vs, K=3) if g["jv"] == jv]
    b = batch(gs, mu, sd); out = {}
    for arch in ARMS_NEW:
        f, f0 = make_obj(b, arch, 1.0, len(vs))
        rng = np.random.default_rng(7)
        w = w_start(arch, 0, len(vs)); w[len(vs) + 1 + NB:] += 0.3 * rng.normal(size=nsize(arch)); w[:len(vs) + 1 + NB] += 0.3 * rng.normal(size=len(vs) + 1 + NB)
        g = np.asarray(f(jnp.asarray(w))[1]); errs = []
        for _ in range(5):
            u = rng.normal(size=len(w)); u /= np.linalg.norm(u); eps = 1e-5
            fd = (float(f0(jnp.asarray(w + eps * u))) - float(f0(jnp.asarray(w - eps * u)))) / (2 * eps)
            errs.append(abs(fd - g @ u) / max(abs(g @ u), 1e-12))
        out[arch] = dict(max_rel_err=float(max(errs)), errs=[float(e) for e in errs], village=int(v0), n_targets=int(len(b["y"])))
    out["pass"] = all(out[a]["max_rel_err"] < 1e-5 for a in ARMS_NEW)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "gradcheck.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


# ---------------- fit stage (Amendment 1: nested pipelines) ----------------
def best_of_inits(b, arch, sw, V, tight_too=False):
    """3 inits, keep the lowest objective. tight_too: also refit each init's result at ftol 1e-13 (warm start), keep the best."""
    best, infos, bt = None, {}, None
    for seed in INITS:
        w, info = fit(b, arch, sw, V, w_start(arch, seed, V)); infos[f"init{seed}"] = info
        if best is None or info["fun"] < best[1]["fun"]:
            best = (w, info, seed)
        if tight_too:
            wt, it = fit(b, arch, sw, V, w, tight=True); infos[f"init{seed}|tight"] = it
            if bt is None or it["fun"] < bt[1]["fun"]:
                bt = (wt, it, seed)
    return best, infos, bt


def gnn_task(args):
    """stage 'grid': (share, rep, arch, s_w) trained on episodes from S \\ D_val, scored on D_val's targets.
    stage 'plan': at the chosen s_w, episodes from all of S (default and tight-tolerance fits).
    stage 'test': at the chosen s_w, episodes from S'_test, scored on D_test's targets."""
    stage, s, rep, arch, sw = args
    t0 = time.time(); vs = all_villages(); V = len(vs)
    mu, sd = std_consts(s, rep, vs)
    base = dict(grid=TAG_VAL, plan=None, test=TAG_TEST)[stage]
    btr = batch(episodes(s, rep, base, vs), mu, sd)
    gate = dict(n_targets=int(len(btr["y"])))                    # graph() asserts the masking checks per episode
    best, infos, bt = best_of_inits(btr, arch, sw, V, tight_too=(stage == "plan"))
    del btr
    out = dict(key=(stage, s, rep, arch, sw), w=best[0], init=best[2], info=infos, gate=gate, mu=mu, sd=sd)
    if bt is not None:
        out["w_tight"], out["init_tight"] = bt[0], bt[2]
    if stage in ("grid", "test"):
        bs = batch(mask_graphs(s, rep, base, vs), mu, sd)
        out["ll"] = ll_eta(predict(bs, arch, best[0], V)[0], bs["y"]); out["gate"]["n_scored"] = int(len(bs["y"]))
    out["sec"] = time.time() - t0
    print(f"{stage} {tg(s, rep)} {arch} sw{sw} init{best[2]} gnorm {best[1]['gnorm']:.2e}"
          + (f" tight gnorm {bt[1]['gnorm']:.2e}" if bt is not None else "")
          + f" success {all(i['success'] for i in infos.values())} {out['sec']:.0f}s", flush=True)
    return out


class DyadCell:
    """Duck-typed household_nn.Cell for m3 fits on arbitrary surveys (observed dyads of `svs`)."""
    def __init__(self, svs):
        self.svs = svs; self.V = len(svs)
        self.off = np.r_[0, np.cumsum([S.n for S in svs])]; self.NT = int(self.off[-1])
        parts = []
        for jv, S in enumerate(svs):
            i, j = S.iu[0][S.sp], S.iu[1][S.sp]; m = len(i)
            parts.append(dict(vi=np.full(m, jv), gi=i + self.off[jv], gj=j + self.off[jv], Xp=S.Xp[S.sp], cp=S.cp[S.sp],
                              P=np.zeros((m, 1)), y=S.A[i, j].astype(float), lab=np.zeros(m, int)))
        self.d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        self.xh = np.zeros((self.NT, 1))


def m3_task(args):
    """Re-survey test for m3 / m3_theta: refit on the S' surveys (test mask [v, rep, 2073]) at household-NN's sigma; score targets."""
    s, rep = args
    t0 = time.time(); vs = all_villages(); V = len(vs)
    sig = json.load(open(os.path.join(HNN, "fits.json")))[tg(s, rep)]["chosen"]["sigma_m3"]
    svs, tgt = [], []
    for v in vs:
        S = SSurvey(v, rep, s); D = drop_set(S.seen, [v, rep, TAG_TEST])
        seen = S.seen.copy(); seen[D] = False
        Sp = SSurvey(v, rep, s, seen=np.flatnonzero(seen)); svs.append(Sp)
        inD = np.zeros(S.n, bool); inD[D] = True; i, j = S.iu
        t = ~seen[i] & ~seen[j] & (inD[i] | inD[j])
        assert S.O[i[t], j[t]].all() and not Sp.sp[t].any()
        tgt.append(t)
    cell = DyadCell(svs); mask = np.ones(len(cell.d["y"]), bool)
    w_dens = np.r_[np.full(V, -2.3), -2.3]
    W, info = {}, {}
    W["m3"], info["m3"] = hn.fit(cell, "m3", None, 0.0, mask, np.r_[w_dens, np.zeros(5 + NB)])
    if sig > 0:
        W["m3_theta"], info["m3_theta"] = hn.fit(cell, "m3", None, sig, mask, np.r_[W["m3"], np.zeros(cell.NT)])
    else:
        W["m3_theta"] = W["m3"]
    test = {}
    for m, w in W.items():
        alpha, beta, B = w[:V], w[V + 1:V + 6], Bfull(w[V + 6:V + 6 + NB]); th = w[V + 6 + NB:] if len(w) > V + 6 + NB else None
        tot = 0.0
        for jv, (Sp, t) in enumerate(zip(svs, tgt)):
            i, j = Sp.iu[0][t], Sp.iu[1][t]
            eta = alpha[jv] + Sp.Xp[t] @ beta + B[Sp.cp[t]]
            if th is not None:
                o = cell.off[jv]; eta = eta + th[i + o] + th[j + o]
            tot += ll_eta(eta, Sp.A[i, j].astype(float))
        test[m] = tot
    test["n_targets"] = int(sum(t.sum() for t in tgt))
    print(f"{tg(s, rep)} m3 refits sigma {sig} gnorm {max(i['gnorm'] for i in info.values()):.2e} success {all(i['success'] for i in info.values())} {time.time() - t0:.0f}s", flush=True)
    return dict(key=(s, rep), test=test, info=info, sigma=sig, sec=time.time() - t0)


def run_fit(workers):
    os.makedirs(OUT, exist_ok=True)
    grid = [("grid", s, rep, a, sw) for a in ARMS_NEW for sw in SW for s in SHARES[::-1] for rep in REPS]
    with get_context("spawn").Pool(workers) as P:
        rm = P.map_async(m3_task, [(s, rep) for s in SHARES for rep in REPS])
        rg = P.map(gnn_task, grid, chunksize=1)
        val = {r["key"][1:]: r["ll"] for r in rg}
        swh = {(s, rep, a): max(SW, key=lambda sw: val[(s, rep, a, sw)]) for s in SHARES for rep in REPS for a in ARMS_NEW}
        print("chosen s_w:", {f"{tg(s, rep)}|{a}": x for (s, rep, a), x in swh.items()}, flush=True)
        st2 = [(stg, s, rep, a, swh[(s, rep, a)]) for stg in ("plan", "test") for s in SHARES[::-1] for rep in REPS for a in ARMS_NEW]
        r2 = P.map(gnn_task, st2, chunksize=1)
        rm = rm.get()
    save, js = dict(villages=np.array(all_villages())), {}
    for s in SHARES:
        for rep in REPS:
            k = tg(s, rep); c = js[k] = dict(val={}, test={}, info={}, chosen={}, gate={}, sec={})
            for r in rg + r2:
                stg, s_, rep_, a, sw = r["key"]
                if (s_, rep_) != (s, rep):
                    continue
                nm = f"{stg}|{a}" + (f"|sw{sw}" if stg == "grid" else "")
                c["info"][nm] = r["info"]; c["chosen"][f"init|{nm}"] = r["init"]; c["gate"][nm] = r["gate"]; c["sec"][nm] = r["sec"]
                c["std_mu"], c["std_sd"] = r["mu"].tolist(), r["sd"].tolist()
                if stg == "grid":
                    c["val"][f"{a}|sw{sw}"] = r["ll"]
                elif stg == "test":
                    c["test"][a] = r["ll"]
                else:
                    save[f"{a}_{k}"] = r["w"]; save[f"{a}_tight_{k}"] = r["w_tight"]; c["chosen"][f"init_tight|{nm}"] = r["init_tight"]
            for a in ARMS_NEW:
                c["chosen"][f"s_w_{a}"] = swh[(s, rep, a)]
            mr = next(r for r in rm if r["key"] == (s, rep))
            c["test"].update(m3=mr["test"]["m3"], m3_theta=mr["test"]["m3_theta"]); c["n_test_targets"] = mr["test"]["n_targets"]
            c["info"]["m3_resurvey"] = mr["info"]; c["sigma_m3"] = mr["sigma"]; c["sec"]["m3_resurvey"] = mr["sec"]
    np.savez_compressed(os.path.join(OUT, "fits.npz"), **save)
    json.dump(js, open(os.path.join(OUT, "fits.json"), "w"), indent=1)
    allinfo = [i for c in js.values() for a in c["info"].values() for i in a.values()]
    print("chosen s_w:", {k: {a: c["chosen"][f"s_w_{a}"] for a in ARMS_NEW} for k, c in js.items()})
    kept = {stg: [c["info"][f"{stg}|{a}"][f"init{c['chosen'][f'init|{stg}|{a}']}"]["gnorm"] for c in js.values() for a in ARMS_NEW] for stg in ("plan", "test")}
    kept["plan_tight"] = [c["info"][f"plan|{a}"][f"init{c['chosen'][f'init_tight|plan|{a}']}|tight"]["gnorm"] for c in js.values() for a in ARMS_NEW]
    print("all success:", all(i["success"] for i in allinfo), "| max gnorm", f"{max(i['gnorm'] for i in allinfo):.2e}",
          "| max gnorm of kept gnn fits", {k: f"{max(x):.2e}" for k, x in kept.items()})
    print("max fit seconds:", round(max(x for c in js.values() for x in c["sec"].values())))


# ---------------- Amendment 2: continue the capped fits ----------------
ST1 = os.path.join(OUT, "fits_stage1")


def cont_unit(args):
    """One init of one stage-1 task. Default fit: kept if it converged; else continued warm from saved weights (plan-stage best
    init, the only weights stage 1 saved) or re-run cold from the same seed with maxfun = 50000 (deterministic: it retraces the
    capped path and continues). Plan stage also: tight fit continued / redone the same way, from this init's final default weights."""
    stage, s, rep, a, sw, seed = args
    t0 = time.time(); vs = all_villages(); V = len(vs); k = tg(s, rep)
    c = json.load(open(ST1 + ".json"))[k]; z = np.load(ST1 + ".npz")
    nm = f"{stage}|{a}" + (f"|sw{sw}" if stage == "grid" else ""); info = c["info"][nm]
    mu, sd = std_consts(s, rep, vs)
    base = dict(grid=TAG_VAL, plan=None, test=TAG_TEST)[stage]
    b = batch(episodes(s, rep, base, vs), mu, sd)
    out = dict(key=args, info={}, mode={})
    old = info[f"init{seed}"]; best_old = c["chosen"][f"init|{nm}"]; w = None
    if not old["success"]:
        if stage == "plan" and seed == best_old:
            w, out["info"]["default"] = fit(b, a, sw, V, z[f"{a}_{k}"]); out["mode"]["default"] = "warm"
        else:
            w, out["info"]["default"] = fit(b, a, sw, V, w_start(a, seed, V)); out["mode"]["default"] = "cold_rerun"
        out["w"] = w
    if stage == "plan" and not info[f"init{seed}|tight"]["success"]:
        if seed == c["chosen"][f"init_tight|{nm}"]:
            w0 = z[f"{a}_tight_{k}"]; out["mode"]["tight"] = "warm"
        else:
            if w is None:
                if seed == best_old:
                    w = z[f"{a}_{k}"]; out["mode"]["default_src"] = "saved"
                else:
                    w, out["info"]["default_rerun"] = fit(b, a, sw, V, w_start(a, seed, V)); out["mode"]["default_src"] = "cold_rerun"
                    out["det_check"] = dict(old=old["fun"], new=out["info"]["default_rerun"]["fun"])
            w0 = w; out["mode"]["tight"] = "rerun_from_default"
        out["w_tight"], out["info"]["tight"] = fit(b, a, sw, V, w0, tight=True)
    if stage in ("grid", "test") and "w" in out:
        bs = batch(mask_graphs(s, rep, base, vs), mu, sd); out["ll"] = ll_eta(predict(bs, a, out["w"], V)[0], bs["y"])
    out["sec"] = time.time() - t0
    print(f"cont {stage} {k} {a} sw{sw} init{seed} " + " ".join(f"{q}:{i['success']}/{i['nit']}/{i['gnorm']:.1e}" for q, i in out["info"].items())
          + f" {out['mode']} {out['sec']:.0f}s", flush=True)
    return out


def det_unit(_):
    """Determinism check: cold re-run of one converged stage-1 init (gnn0, s5_r0 grid, smallest converged) must reproduce its objective."""
    vs = all_villages(); V = len(vs); c = json.load(open(ST1 + ".json"))["s5_r0"]
    cands = [(sw, sd_) for sw in SW for sd_ in INITS if c["info"][f"grid|gnn0|sw{sw}"][f"init{sd_}"]["success"]]
    sw, seed = min(cands, key=lambda x: c["info"][f"grid|gnn0|sw{x[0]}"][f"init{x[1]}"]["nit"])
    mu, sd = std_consts(0.05, 0, vs); b = batch(episodes(0.05, 0, TAG_VAL, vs), mu, sd)
    import scipy.optimize
    _, info = fit(b, "gnn0", sw, V, w_start("gnn0", seed, V))
    old = c["info"][f"grid|gnn0|sw{sw}"][f"init{seed}"]
    return dict(sw=sw, seed=seed, old_fun=old["fun"], new_fun=info["fun"], old_nit=old["nit"], new_nit=info["nit"], equal=old["fun"] == info["fun"] and old["nit"] == info["nit"])


def run_cont(workers):
    st1 = json.load(open(ST1 + ".json")); z1 = np.load(ST1 + ".npz")
    units = []
    for k, c in st1.items():
        s, rep = next((s, r) for s in SHARES for r in REPS if tg(s, r) == k)
        for nm, info in c["info"].items():
            stage = nm.split("|")[0]
            if stage not in ("grid", "plan", "test"):
                continue
            a = nm.split("|")[1]; sw = float(nm.split("|sw")[1]) if stage == "grid" else c["chosen"][f"s_w_{a}"]
            for seed in INITS:
                if not info[f"init{seed}"]["success"] or (stage == "plan" and not info[f"init{seed}|tight"]["success"]):
                    units.append((stage, s, rep, a, sw, seed))
    units.sort(key=lambda u: (u[0] != "plan", -u[1], u[3] != "gnn2"))       # longest first
    print(f"{len(units)} units", flush=True)
    with get_context("spawn").Pool(workers) as P:
        dr = P.map_async(det_unit, [0])
        res = P.map(cont_unit, units, chunksize=1)
        det = dr.get()[0]
    print("determinism check:", det, flush=True)
    capped = [(r["key"], q) for r in res for q, i in r["info"].items() if not i["success"]]
    js = json.loads(json.dumps(st1)); save = {f: z1[f] for f in z1.files}
    for r in res:                                                     # merge: completed infos replace the capped ones
        stage, s, rep, a, sw, seed = r["key"]; k = tg(s, rep); c = js[k]
        nm = f"{stage}|{a}" + (f"|sw{sw}" if stage == "grid" else ""); inf = c["info"][nm]
        if "default" in r["info"]:
            inf[f"init{seed}|stage1"] = inf[f"init{seed}"]; inf[f"init{seed}"] = dict(r["info"]["default"], mode=r["mode"]["default"])
        if "tight" in r["info"]:
            inf[f"init{seed}|tight|stage1"] = inf[f"init{seed}|tight"]; inf[f"init{seed}|tight"] = dict(r["info"]["tight"], mode=r["mode"]["tight"])
    for k, c in js.items():                                           # redo best-of-inits
        for nm, inf in c["info"].items():
            stage = nm.split("|")[0]
            if stage not in ("grid", "plan", "test"):
                continue
            a = nm.split("|")[1]
            bi = min(INITS, key=lambda sd_: inf[f"init{sd_}"]["fun"]); old_bi = c["chosen"][f"init|{nm}"]
            rr = {r["key"][5]: r for r in res if tg(r["key"][1], r["key"][2]) == k and f"{r['key'][0]}|{r['key'][3]}" + (f"|sw{r['key'][4]}" if r["key"][0] == "grid" else "") == nm}
            c["chosen"][f"init|{nm}"] = bi; c.setdefault("cont", {})[nm] = dict(best_stage1=old_bi, best=bi)
            if bi in rr and "w" in rr[bi]:
                if stage == "grid":
                    c["val"][f"{a}|sw{nm.split('|sw')[1]}"] = rr[bi]["ll"]
                elif stage == "test":
                    c["test"][a] = rr[bi]["ll"]
                else:
                    save[f"{a}_{k}"] = rr[bi]["w"]
            else:
                assert bi == old_bi                                   # an untouched converged init cannot overtake (see docstring)
            if stage == "plan":
                bt = min(INITS, key=lambda sd_: inf[f"init{sd_}|tight"]["fun"]); old_bt = c["chosen"][f"init_tight|{nm}"]
                c["chosen"][f"init_tight|{nm}"] = bt
                if bt in rr and "w_tight" in rr[bt]:
                    save[f"{a}_tight_{k}"] = rr[bt]["w_tight"]
                else:
                    assert bt == old_bt
    changed = []
    for k, c in js.items():                                           # redo the s_w choice
        for a in ARMS_NEW:
            swh = max(SW, key=lambda sw: c["val"][f"{a}|sw{sw}"])
            if swh != c["chosen"][f"s_w_{a}"]:
                changed.append((k, a, c["chosen"][f"s_w_{a}"], swh)); c["chosen"][f"s_w_{a}"] = swh
    js["_cont"] = dict(n_units=len(units), capped_again=[list(map(str, x)) for x in capped], determinism=det, sw_changed=changed)
    np.savez_compressed(os.path.join(OUT, "fits.npz"), **save)
    json.dump(js, open(os.path.join(OUT, "fits.json"), "w"), indent=1)
    print("capped again:", capped)
    print("s_w changed:", changed)
    print("chosen s_w:", {k: {a: c["chosen"][f"s_w_{a}"] for a in ARMS_NEW} for k, c in js.items() if not k.startswith("_")})


# ---------------- Amendment 3: tight tolerance for every GNN fit (grid and test; plan is already tight) ----------------
FC = os.path.join(OUT, "fits_cont")            # post-continuation fits (Amendment 2), the source for this stage
TU = os.path.join(OUT, "tight_units")
CUTOFF = "2026-12-14 12:00"


def tight_unit(args):
    """One init of a grid or test task, refit at ftol 1e-13 / gtol 1e-6 from the same seed's initial point. L-BFGS-B's iterates do
    not depend on ftol/gtol, so the run passes through the default fit's end point (checked) and continues. A capped run is
    continued once, warm, from its final weights."""
    pri, stage, s, rep, a, sw, seed = args
    t0 = time.time(); vs = all_villages(); V = len(vs); k = tg(s, rep)
    c = json.load(open(FC + ".json"))[k]
    nm = f"{stage}|{a}" + (f"|sw{sw}" if stage == "grid" else ""); d = c["info"][nm][f"init{seed}"]
    mu, sd = std_consts(s, rep, vs); base = dict(grid=TAG_VAL, test=TAG_TEST)[stage]
    b = batch(episodes(s, rep, base, vs), mu, sd)
    w, info, rec = fit(b, a, sw, V, w_start(a, seed, V), tight=True, at=d["nit"])
    out = dict(key=[stage, s, rep, a, sw, seed], pri=pri, info=info, mode="cold_same_seed",
               passthrough=dict(at=d["nit"], default_fun=d["fun"], fun_at=rec["fun"], n_callbacks=rec["n_callbacks"],
                                equal=rec["fun"] == d["fun"]))
    if not info["success"]:
        w, out["info_cont"] = fit(b, a, sw, V, w, tight=True); out["mode"] = "cold_same_seed+warm_continue"
    del b
    fin = out.get("info_cont", info)
    bs = batch(mask_graphs(s, rep, base, vs), mu, sd); out["ll"] = ll_eta(predict(bs, a, w, V)[0], bs["y"])
    os.makedirs(TU, exist_ok=True)
    np.save(os.path.join(TU, f"{stage}_{k}_{a}_sw{sw}_i{seed}.npy"), w)
    out["sec"] = time.time() - t0
    print(f"tight {stage} {k} {a} sw{sw} init{seed} {fin['success']}/{info['nit']}" + (f"+{fin['nit']}" if "info_cont" in out else "")
          + f"/{fin['gnorm']:.1e} pass {out['passthrough']['equal']} {out['sec']:.0f}s", flush=True)   # ll not printed (blinding)
    return out


def am3_units():
    fc = json.load(open(FC + ".json")); units = []
    for k, c in fc.items():
        if k.startswith("_"):
            continue
        s, rep = next((s, r) for s in SHARES for r in REPS if tg(s, r) == k)
        for a in ARMS_NEW:
            for seed in INITS:
                units.append((0, "test", s, rep, a, c["chosen"][f"s_w_{a}"], seed))
            order = sorted(SW, key=lambda sw: -c["val"][f"{a}|sw{sw}"])      # chosen s_w first, then the runner-up (not printed)
            for r_, sw in enumerate(order):
                for seed in INITS:
                    units.append((1 if r_ < 2 else 2, "grid", s, rep, a, sw, seed))
    return sorted(units, key=lambda u: (u[0], -u[2], u[4] != "gnn2"))       # priority, then longest first


def run_tight(workers):
    pp = TU + ".jsonl"
    done = {tuple(r["key"]) for r in map(json.loads, open(pp))} if os.path.exists(pp) else set()
    units = [u for u in am3_units() if tuple(u[1:]) not in done]
    print(f"{len(units)} units to run ({len(done)} done)", flush=True)
    with get_context("spawn").Pool(workers) as P:
        for r in P.imap_unordered(tight_unit, units, chunksize=1):
            with open(pp, "a") as fh:
                fh.write(json.dumps(r) + "\n")


def merge_tight():
    """Best-of-inits and s_w choice from the tight fits. Anything not run, or capped after one continuation, keeps its
    default-tolerance value, labelled provisional / unresolved."""
    fc = json.load(open(FC + ".json")); js = json.loads(json.dumps(fc))
    res = {tuple(r["key"]): r for r in map(json.loads, open(TU + ".jsonl"))} if os.path.exists(TU + ".jsonl") else {}
    rep_ = dict(not_run=[], unresolved=[], passthrough_fail=[], sw_changed=[], sw_provisional=[])
    for r in res.values():
        if not r["passthrough"]["equal"]:
            rep_["passthrough_fail"].append(dict(key=r["key"], **r["passthrough"]))
    for k, c in js.items():
        if k.startswith("_"):
            continue
        s, rep = next((s, r) for s in SHARES for r in REPS if tg(s, r) == k)
        c["val_default"], c["test_default"] = dict(c["val"]), dict(c["test"]); c["am3"] = {}
        c["status"] = {}                                          # 'tight' or a provisional label, per val/test entry (read by summary)
        for a in ARMS_NEW:
            c["chosen"][f"plan_sw_{a}"] = c["chosen"][f"s_w_{a}"]    # s_w the saved plan weights were fit at (job asserts)
            pts = [("grid", sw) for sw in SW] + [("test", c["chosen"][f"s_w_{a}"])]
            for stage, sw in pts:
                rr = {sd_: res.get((stage, s, rep, a, sw, sd_)) for sd_ in INITS}
                nm = f"{stage}|{a}" + (f"|sw{sw}" if stage == "grid" else "")
                vk = f"val|{a}|sw{sw}" if stage == "grid" else f"test|{a}"
                if any(x is None for x in rr.values()):
                    c["am3"][nm] = "not_run_provisional_default"; rep_["not_run"].append((k, nm))
                    c["status"][vk] = "PROVISIONAL default tolerance (tight fit not run)"; continue
                fin = {sd_: x.get("info_cont", x["info"]) for sd_, x in rr.items()}
                for sd_, x in rr.items():                         # a failed pass-through check counts as unresolved
                    if not x["passthrough"]["equal"]:
                        fin[sd_] = dict(fin[sd_], success=False)
                conv = [sd_ for sd_ in INITS if fin[sd_]["success"]]
                bi = min(conv, key=lambda sd_: fin[sd_]["fun"]) if conv else None
                capped = [sd_ for sd_ in INITS if not fin[sd_]["success"]]
                if capped:
                    alt = min(INITS, key=lambda sd_: fin[sd_]["fun"])
                    rep_["unresolved"].append(dict(cell=k, point=nm, capped=capped,
                                                   gap_to_best_converged={sd_: fin[sd_]["fun"] - (fin[bi]["fun"] if bi is not None else np.nan) for sd_ in capped},
                                                   best_init_if_capped_counted=alt, best_converged=bi))
                    c["am3"][nm] = dict(status="unresolved", best_converged=bi, ll_if_capped_counted=rr[alt]["ll"])
                    if bi is None:
                        c["status"][vk] = "PROVISIONAL default tolerance (all tight inits unresolved)"; continue
                    c["status"][vk] = "UNRESOLVED: best converged tight init, other inits capped"
                else:
                    c["am3"][nm] = dict(status="tight", best=bi); c["status"][vk] = "tight"
                if stage == "grid":
                    c["val"][f"{a}|sw{sw}"] = rr[bi]["ll"]
                else:
                    c["test"][a] = rr[bi]["ll"]
                c["chosen"][f"init_am3|{nm}"] = bi
            resolved = all(isinstance(c["am3"].get(f"grid|{a}|sw{sw}"), dict) and c["am3"][f"grid|{a}|sw{sw}"]["status"] == "tight" for sw in SW)
            swh = max(SW, key=lambda sw: c["val"][f"{a}|sw{sw}"])
            if not resolved:                                      # mixed tight/default comparison: never acted on
                rep_["sw_provisional"].append((k, a)); c["am3"][f"s_w_{a}"] = "provisional"
                c["chosen"][f"s_w_{a}_provisional"] = swh
                # does s_w flip if each unresolved point used its capped-counted ll instead?
                vv = dict(c["val"])
                for sw in SW:
                    q = c["am3"].get(f"grid|{a}|sw{sw}")
                    if isinstance(q, dict) and q["status"] == "unresolved":
                        vv[f"{a}|sw{sw}"] = q["ll_if_capped_counted"]
                c["am3"][f"s_w_{a}_if_capped_counted"] = max(SW, key=lambda sw: vv[f"{a}|sw{sw}"])
                continue
            if swh != c["chosen"][f"s_w_{a}"]:                    # plan and test were fit at the old s_w: mark stale, refit needed
                rep_["sw_changed"].append((k, a, c["chosen"][f"s_w_{a}"], swh)); c["chosen"][f"s_w_{a}_default"] = c["chosen"][f"s_w_{a}"]
                c["chosen"][f"s_w_{a}"] = swh; c["am3"][f"refit_needed_{a}"] = True
                c.setdefault("test_stale", {})[a] = c["test"][a]; c["test"][a] = None
                c["status"][f"test|{a}"] = "STALE: s_w changed, plan and test refit needed"
    js["_am3"] = rep_
    json.dump(js, open(os.path.join(OUT, "fits.json"), "w"), indent=1)
    print(json.dumps({q: v for q, v in rep_.items()}, indent=1, default=str))
    print("chosen s_w:", {k: {a: c["chosen"][f"s_w_{a}"] for a in ARMS_NEW} for k, c in js.items() if not k.startswith("_")})


def refit_unit(args):
    """Amendment 3, s_w changed: one init at the new s_w. plan: default fit, then the tight fit warm-restarted from it (as the plan
    stage did); test: tight fit from the seed's initial point. Any capped fit is continued once, warm."""
    stage, s, rep, a, sw, seed = args
    t0 = time.time(); vs = all_villages(); V = len(vs); k = tg(s, rep)
    mu, sd = std_consts(s, rep, vs); base = dict(plan=None, test=TAG_TEST)[stage]
    b = batch(episodes(s, rep, base, vs), mu, sd); out = dict(key=list(args), info={})

    def run(q, w0, tight):
        w, i = fit(b, a, sw, V, w0, tight=tight); out["info"][q] = i
        if not i["success"]:
            w, out["info"][q + "_cont"] = fit(b, a, sw, V, w, tight=tight)
        return w
    if stage == "plan":
        w = run("default", w_start(a, seed, V), False)
        np.save(os.path.join(TU, f"refit_plan_{k}_{a}_sw{sw}_i{seed}_default.npy"), w)
        w = run("tight", w, True)
    else:
        w = run("tight", w_start(a, seed, V), True)
        bs = batch(mask_graphs(s, rep, base, vs), mu, sd); out["ll"] = ll_eta(predict(bs, a, w, V)[0], bs["y"])
    np.save(os.path.join(TU, f"refit_{stage}_{k}_{a}_sw{sw}_i{seed}.npy"), w)
    out["sec"] = time.time() - t0
    print(f"refit {stage} {k} {a} sw{sw} init{seed} " + " ".join(f"{q}:{i['success']}/{i['nit']}/{i['gnorm']:.1e}" for q, i in out["info"].items())
          + f" {out['sec']:.0f}s", flush=True)
    return out


def run_refit(workers):
    js = json.load(open(os.path.join(OUT, "fits.json")))
    units = [(st_, s, rep, a, c["chosen"][f"s_w_{a}"], seed) for k, c in js.items() if not k.startswith("_")
             for s, rep in [next((s, r) for s in SHARES for r in REPS if tg(s, r) == k)]
             for a in ARMS_NEW if c["am3"].get(f"refit_needed_{a}") for st_ in ("plan", "test") for seed in INITS]
    pp = TU + "_refit.jsonl"
    done = {tuple(r["key"]) for r in map(json.loads, open(pp))} if os.path.exists(pp) else set()
    units = [u for u in units if u not in done]
    print(f"{len(units)} refit units", flush=True)
    with get_context("spawn").Pool(workers) as P:
        for r in P.imap_unordered(refit_unit, units, chunksize=1):
            with open(pp, "a") as fh:
                fh.write(json.dumps(r) + "\n")


def merge_refit():
    js = json.load(open(os.path.join(OUT, "fits.json"))); z = np.load(os.path.join(OUT, "fits.npz")); save = {f: z[f] for f in z.files}
    res = [json.loads(l) for l in open(TU + "_refit.jsonl")]; rep_ = []
    fin = lambda r, q: r["info"].get(q + "_cont", r["info"][q])
    for k, c in js.items():
        if k.startswith("_"):
            continue
        for a in ARMS_NEW:
            if not c["am3"].get(f"refit_needed_{a}"):
                continue
            sw = c["chosen"][f"s_w_{a}"]
            rr = {st_: {r["key"][5]: r for r in res if r["key"][0] == st_ and tg(r["key"][1], r["key"][2]) == k and r["key"][3] == a and r["key"][4] == sw}
                  for st_ in ("plan", "test")}
            assert all(len(rr[st_]) == len(INITS) for st_ in rr), (k, a)
            cp = [i for i in INITS if fin(rr["plan"][i], "default")["success"]]
            ct = [i for i in INITS if fin(rr["plan"][i], "tight")["success"]]
            cs = [i for i in INITS if fin(rr["test"][i], "tight")["success"]]
            bi = min(cp, key=lambda i: fin(rr["plan"][i], "default")["fun"]); bt = min(ct, key=lambda i: fin(rr["plan"][i], "tight")["fun"])
            bs_ = min(cs, key=lambda i: fin(rr["test"][i], "tight")["fun"])
            save[f"{a}_{k}"] = np.load(os.path.join(TU, f"refit_plan_{k}_{a}_sw{sw}_i{bi}_default.npy"))
            save[f"{a}_tight_{k}"] = np.load(os.path.join(TU, f"refit_plan_{k}_{a}_sw{sw}_i{bt}.npy"))
            c["test"][a] = rr["test"][bs_]["ll"]; c["status"][f"test|{a}"] = "tight"
            c["chosen"][f"plan_sw_{a}"] = sw; c["chosen"].update({f"init_refit|plan|{a}": bi, f"init_tight_refit|plan|{a}": bt, f"init_refit|test|{a}": bs_})
            c["info"][f"refit|{a}|sw{sw}"] = {f"{st_}|init{i}": r["info"] for st_ in rr for i, r in rr[st_].items()}
            c["am3"][f"refit_needed_{a}"] = False
            capped = [(st_, i) for st_ in rr for i in INITS for q in rr[st_][i]["info"] if not q.endswith("_cont") and not fin(rr[st_][i], q)["success"]]
            rep_.append(dict(cell=k, arm=a, sw=sw, plan_init=bi, tight_init=bt, test_init=bs_, capped_after_continue=capped))
    js["_am3"]["refit"] = rep_
    np.savez_compressed(os.path.join(OUT, "fits.npz"), **save)
    json.dump(js, open(os.path.join(OUT, "fits.json"), "w"), indent=1)
    print(json.dumps(rep_, indent=1))


# ---------------- planning job ----------------
def job(args, scores_open=True):
    v, rep = args
    t0 = time.time()
    vs = all_villages(); jv = vs.index(v); V = len(vs)
    z = np.load(os.path.join(OUT, "fits.npz")); assert list(z["villages"]) == vs
    zh = np.load(os.path.join(HNN, "fits.npz")); assert list(zh["villages"]) == vs
    old = hn.OLD[(v, rep)]; hrow = HROWS[(v, rep)]
    X = hn.nn_inputs(vs)[v]
    off = int(sum(len(village(u)[0]) for u in vs[:jv]))
    A, _ = village(v); n = len(A); deg = A.sum(1)
    p = R / (kappa(A) - 1); ns = max(2, int(round(0.03 * n))); kmax = int(np.ceil(0.15 * n))
    Ks = [int(np.ceil(b * n)) for b in BUDGETS]
    Us, Ss = draws(n, NSCORE, ns, np.random.default_rng([v, rep, int(10 * R), 2]))
    LEt = live_edges(A[None].astype(float), Us, p); del Us
    sc = lambda O: float(cascade_sizes(LEt, Ss, n, O).mean())
    scores = lambda o: {str(K): sc(o[:K]) for K in Ks}
    res = dict(v=v, rep=rep, n=n, p=p, Ks=Ks, gate={}, arms={}, diag={}, sec={})
    res["gate"]["R_n_Ks_p"] = bool(n == old["n"] and Ks == old["Ks"] and abs(p - old["p"]) < 1e-12)
    res["empty"] = sc([]); res["gate"]["R_empty_equal"] = abs(res["empty"] - old["empty"]["mean"]) < 1e-9
    o = old["arms"]["oracle"]["order"]; res["arms"]["oracle"] = dict(order=o, scores=scores(o))
    res["gate"]["R_oracle_scores_equal"] = all(abs(res["arms"]["oracle"]["scores"][str(K)] - old["arms"]["oracle"]["scores"][str(K)]["mean"]) < 1e-9 for K in Ks)
    rnd = old["arms"]["random"]["orders"]; rs = [scores(x) for x in rnd]
    res["arms"]["random"] = dict(scores={str(K): float(np.mean([x[str(K)] for x in rs])) for K in Ks})
    res["gate"]["R_random_scores_equal"] = all(abs(rs[d][str(K)] - old["arms"]["random"]["scores"][d][str(K)]["mean"]) < 1e-9 for d in range(len(rnd)) for K in Ks)
    rank = lambda x: [int(i) for i in np.argsort(-x, kind="stable")[:kmax]]
    fj = FJ
    for s in SHARES:
        S = SSurvey(v, rep, s); k = tg(s, rep)
        res["gate"][f"G1_{k}"] = [int(i) for i in np.flatnonzero(S.seen)] == old["seen"][st(s)]
        dg = res["diag"].setdefault(k, {})
        # new arms
        g = graph(S, X, S.seen.copy()); g["jv"] = jv
        b = batch([g], np.array(fj[k]["std_mu"]), np.array(fj[k]["std_sd"]))
        for a in ARMS_NEW:
            assert fj[k]["chosen"].get(f"plan_sw_{a}", fj[k]["chosen"][f"s_w_{a}"]) == fj[k]["chosen"][f"s_w_{a}"], "plan weights stale"
            eta, sv = predict(b, a, z[f"{a}_tight_{k}"], V)      # Amendment 3: planning arms use the tight plan weights
            P = np.zeros((n, n)); P[b["ti"], b["tj"]] = -np.expm1(-np.exp(eta))
            ek = S.AS.sum(1) + (P + P.T).sum(1)
            res["arms"][f"{a}_{k}"] = dict(order=rank(ek))
            dg[f"corr_{a}"] = float(np.corrcoef(ek, deg)[0, 1]); dg[f"eksum_{a}"] = float(ek.sum() / deg.sum())
            if a == "gnn2":
                dg["s_gnn2"] = sv.tolist()
            if f"{a}_{k}" in z.files:                           # Amendment 1/3: default-tolerance plan vs the tight plan (diagnostic)
                eta_t, _ = predict(b, a, z[f"{a}_{k}"], V)
                Pt = np.zeros((n, n)); Pt[b["ti"], b["tj"]] = -np.expm1(-np.exp(eta_t))
                ot = rank(S.AS.sum(1) + (Pt + Pt.T).sum(1)); od = res["arms"][f"{a}_{k}"]["order"]
                dg[f"tight_sets_differ_{a}"] = {str(K): set(ot[:K]) != set(od[:K]) for K in Ks}
        # reused arms: recompute from household_nn fits and gate against household_nn's saved orders
        for m in ("m3", "m3_theta"):
            ek = hn.Ek_of(S, hn.hidden_p(S, X, "m3", zh[f"{m}_{k}"], jv, off, V))
            res["arms"][f"{m}_{k}"] = dict(order=rank(ek))
            dg[f"corr_{m}"] = float(np.corrcoef(ek, deg)[0, 1]); dg[f"eksum_{m}"] = float(ek.sum() / deg.sum())
        w = zh[f"m3_theta_{k}"]; nb = V + 1 + 5 + NB
        dg["theta"] = (w[nb:][off:off + n] if len(w) > nb else np.zeros(n)).tolist()
        sd_ = hn.scaled_degree(S); res["arms"][f"scaled_{k}"] = dict(order=rank(sd_)); dg["corr_scaled"] = float(np.corrcoef(sd_, deg)[0, 1])
        res["arms"][f"observed_{k}"] = dict(order=rank(S.AS.sum(1)))
        for m in ("m3", "m3_theta", "scaled", "observed"):
            res["gate"][f"R_reused_order_equal_{m}_{k}"] = res["arms"][f"{m}_{k}"]["order"] == hrow["arms"][f"{m}_{k}"]["order"]
        res["gate"][f"mask_planning_{k}"] = bool(not (S.seen[b["ti"]] | S.seen[b["tj"]]).any())
    dg0 = res["diag"]
    t = time.time()
    for a, d in res["arms"].items():
        if a not in ("oracle", "random"):
            d["scores"] = scores(d["order"])
    for a, d in res["arms"].items():                                # reused arms' scores equal household_nn's exactly
        if a.split("_s")[0] in ("m3", "m3_theta", "scaled", "observed"):
            res["gate"][f"R_reused_scores_equal_{a}"] = all(d["scores"][str(K)] == hrow["arms"][a]["scores"][str(K)] for K in Ks)
    res["sec"]["scoring"] = time.time() - t
    res["t"] = time.time() - t0
    if not scores_open:
        for d in res["arms"].values():
            d.pop("scores", None)
        res.pop("empty", None)
        for dd in dg0.values():
            for q in [q for q in dd if q.startswith(("corr_", "eksum_", "s_gnn2", "theta"))]:
                dd.pop(q)
    print(f"v{v} rep{rep} n{n} {res['t']:.0f}s gate={all(res['gate'].values())}", flush=True)
    return res


HROWS, FJ = {}, {}


def _init():
    hn._init()
    for r in map(json.loads, open(os.path.join(HNN, "jobs.jsonl"))):
        HROWS[(r["v"], r["rep"])] = r
    FJ.update(json.load(open(os.path.join(OUT, "fits.json"))))


def _pilot(a):
    return job(a, scores_open=False)


def pilot_vs():
    vs = all_villages(); return sorted(vs, key=lambda v: (-len(village(v)[0]), v))[:9]


# ---------------- summary ----------------
def summary():
    from summ_budget import vboot
    rows = [json.loads(l) for l in open(os.path.join(OUT, "jobs.jsonl"))]
    fj = {k: c for k, c in json.load(open(os.path.join(OUT, "fits.json"))).items() if not k.startswith("_")}
    reg = hn.reg
    mci = lambda f: (lambda vals: dict(mean=float(np.mean(vals)), se=vboot(rows, f), n=len(vals)))([f(x) for x in rows])
    ARMS = ARMS_NEW + ["m3_theta", "m3", "scaled", "observed"]
    gf = {}
    for r in rows:
        for k, ok in r["gate"].items():
            g = re.sub(r"_s\d+_r\d+$", "", k)
            gf[g] = gf.get(g, 0) + int(not ok)
    out = dict(n_jobs=len(rows), gate_failures=gf, regret={}, diff={})
    for bi, b in enumerate(BUDGETS):
        for s in SHARES:
            for a in ARMS:
                out["regret"][f"b{int(100 * b)}|{st(s)}|{a}"] = mci(lambda x, a=a, s=s, bi=bi: reg(x, f"{a}_{tg(s, x['rep'])}", bi))
        out["regret"][f"b{int(100 * b)}|random"] = mci(lambda x, bi=bi: reg(x, "random", bi))
    pairs = [("gnn2", "m3_theta"), ("gnn2", "gnn0"), ("gnn2", "scaled"), ("gnn0", "m3_theta"), ("gnn2", "m3"), ("m3_theta", "m3")]
    for bi, b in enumerate(BUDGETS):
        for s in SHARES:
            for a1, a2 in pairs:
                out["diff"][f"b{int(100 * b)}|{st(s)}|{a1}-{a2}"] = mci(lambda x, a1=a1, a2=a2, s=s, bi=bi: reg(x, f"{a1}_{tg(s, x['rep'])}", bi) - reg(x, f"{a2}_{tg(s, x['rep'])}", bi))
    corr = {f"{st(s)}|{m}": float(np.mean([x["diag"][tg(s, x["rep"])][f"corr_{m}"] for x in rows])) for s in SHARES for m in ARMS_NEW + ["m3_theta", "m3", "scaled"]}
    out["corr"] = corr
    out["eksum"] = {f"{st(s)}|{m}": float(np.mean([x["diag"][tg(s, x["rep"])][f"eksum_{m}"] for x in rows])) for s in SHARES for m in ARMS_NEW + ["m3_theta", "m3"]}
    # exploratory: s_i (gnn2) vs theta_i (m3_theta) and vs true degree, mean within-village correlation
    from vmodel import village as vil
    ex = {}
    for s in SHARES:
        a, bb = [], []
        for x in rows:
            dg = x["diag"][tg(s, x["rep"])]; sv, th = np.array(dg["s_gnn2"]), np.array(dg["theta"]); deg = vil(x["v"])[0].sum(1)
            if sv.std() > 0 and th.std() > 0:
                a.append(np.corrcoef(sv, th)[0, 1])
            if sv.std() > 0:
                bb.append(np.corrcoef(sv, deg)[0, 1])
        ex[st(s)] = dict(corr_s_theta=float(np.mean(a)) if a else None, corr_s_deg=float(np.mean(bb)) if bb else None, n=len(a))
    out["exploratory_s"] = ex
    bad = {k: {q: v for q, v in c.get("status", {}).items() if v != "tight"} for k, c in fj.items()}
    bad = {k: v for k, v in bad.items() if v}
    if any("status" not in c for c in fj.values()):
        raise SystemExit("fits.json has no Amendment 3 status: run merge first")
    if bad and os.environ.get("GNN_ALLOW_PROVISIONAL") != "1":
        raise SystemExit(f"non-tight entries (set GNN_ALLOW_PROVISIONAL=1 to report them labelled): {bad}")
    out["provisional"] = bad
    out["test_ll"] = {k: {m: c["test"][m] for m in ARMS_NEW + ["m3_theta", "m3"]} for k, c in fj.items()}
    out["val"] = {k: c["val"] for k, c in fj.items()}
    out["chosen"] = {k: c["chosen"] for k, c in fj.items()}
    Vd = {}
    Vd["GN1"] = dict(diff=out["diff"]["b10|10|gnn2-m3_theta"]); Vd["GN1"]["holds"] = abs(Vd["GN1"]["diff"]["mean"]) <= 0.01
    Vd["GN2"] = dict(diff=out["diff"]["b10|10|gnn2-gnn0"]); Vd["GN2"]["holds"] = abs(Vd["GN2"]["diff"]["mean"]) <= 0.01
    dd = out["diff"]["b10|10|gnn2-scaled"]; Vd["GN3"] = dict(diff=dd, holds=bool(dd["mean"] < 0 and -dd["mean"] > 2 * dd["se"]))
    Vd["GN4"] = dict(cells={k: x["gnn2"] - x["m3"] for k, x in out["test_ll"].items()}); Vd["GN4"]["holds"] = all(d > 0 for d in Vd["GN4"]["cells"].values())
    Vd["GN5"] = {st(s): corr[f"{st(s)}|gnn2"] - corr[f"{st(s)}|m3_theta"] for s in SHARES}; Vd["GN5"]["holds"] = all(abs(Vd["GN5"][st(s)]) < 0.02 for s in SHARES)
    out["predictions"] = Vd
    out["verdicts"] = {k: "SUPPORTED" if x["holds"] else "NOT SUPPORTED" for k, x in Vd.items()}
    out["hours_cpu"] = float(sum(x["t"] for x in rows) / 3600)
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    L = [f"{k}: {x['mean']:.3f} ({x['se']:.3f})" for k, x in out["regret"].items()] + [f"{k}: {x['mean']:+.3f} ({x['se']:.3f})" for k, x in out["diff"].items()]
    L += [f"corr {k}: {x:.3f}" for k, x in corr.items()] + [f"test_ll {k}: " + json.dumps({m: round(y, 1) for m, y in x.items()}) for k, x in out["test_ll"].items()]
    L += [f"exploratory {k}: {json.dumps(x)}" for k, x in ex.items()]
    open(os.path.join(OUT, "summary.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(json.dumps({k: out[k] for k in ("verdicts", "gate_failures", "chosen", "hours_cpu")}, indent=1))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    c = sys.argv[1]
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 9
    if c == "gradcheck":
        gradcheck()
    elif c == "fit":
        run_fit(w)
    elif c == "cont":
        run_cont(w)
    elif c == "tight":
        run_tight(w)
    elif c == "merge":
        merge_tight()
    elif c == "refit":
        run_refit(w)
    elif c == "merge_refit":
        merge_refit()
    elif c in ("pilot", "jobs"):
        _init()
        if c == "pilot":
            jobs, fn, pp = [(v, rep) for v in pilot_vs() for rep in REPS], _pilot, os.path.join(OUT, "pilot.jsonl")
        else:
            pp = os.path.join(OUT, "jobs.jsonl"); fn = job
            done = {(r["v"], r["rep"]) for r in map(json.loads, open(pp))} if os.path.exists(pp) else set()
            jobs = sorted([(v, rep) for rep in REPS for v in all_villages() if (v, rep) not in done], key=lambda x: -len(village(x[0])[0]))
        t = time.time()
        with get_context("fork").Pool(w) as pool:
            for r in pool.imap_unordered(fn, jobs):
                with open(pp, "a") as fh:
                    fh.write(json.dumps(r) + "\n")
        print(f"wall {time.time() - t:.0f}s")
    elif c == "summary":
        summary()
