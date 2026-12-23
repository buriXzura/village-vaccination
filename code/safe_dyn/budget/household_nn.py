"""Neural tie model vs M3 on the household network, with and without sociability (ideas/spec-household-nn-2026-12-10.md).
python household_nn.py fit [workers]      per (share, rep): splits, s_w / sigma grids, train+val fits, planning fits -> results/household_nn/fits.*
                                          prints only the chosen s_w and sigma, gradient norms and P0a/P0b (no held-out log-likelihood)
python household_nn.py pilot [workers]    9 largest villages x reps 0-1, gates + seconds only -> pilot.jsonl
python household_nn.py jobs [workers]     68 villages x reps 0-1 -> jobs.jsonl
python household_nn.py summary            -> summary.json / summary.txt (opens held-out log-likelihoods and regret)
Survey = survey_share.SSurvey (first ceil(s n) of permutation [v, rep, 2031]); oracle, L(empty), random reused from survey-share jobs.jsonl."""
import os, sys, json, time
from multiprocessing import get_context
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "cascade"))
sys.path.insert(0, os.path.join(HERE, "..", "villages"))
from m3 import PID, PAIRS, FREE, Bfull  # noqa: E402
from survey_share import SSurvey  # noqa: E402
from run_budget import draws, NSCORE, BUDGETS  # noqa: E402
from common import live_edges, cascade_sizes  # noqa: E402
from vmodel import village, kappa  # noqa: E402
from features import raw_household, features  # noqa: E402
from run3 import all_villages  # noqa: E402

OUT = os.path.join(HERE, "results", "household_nn")
SS = os.path.join(HERE, "results", "survey_share")
AB = os.path.join(HERE, "results", "ablation")
SHARES, REPS, R = [0.05, 0.10, 0.20], [0, 1], 1.0
SW = [0.3, 1.0, 3.0]
SIGMAS = [0.0, 0.25, 0.5, 0.75, 1.0]
INITS = [0, 1, 2]
HID = 16
MAXIT = 50000                       # NN fits need more than fit_map's 5000 L-BFGS iterations (set before any gate)
G = 5
MODELS = ["m3", "nn", "m3_theta", "nn_theta"]


def st(s):
    return f"{int(round(100 * s))}"


def tg(s, rep):
    return f"s{st(s)}_r{rep}"


# ---------------- household attributes for the NN ----------------
_X = {}


def nn_inputs(vs):
    """x_i = (leader, educ std, rooms std, caste one-hot 5); educ = household max ordinal, rooms imputed by the village median
    (as features.py); standardised with the pooled mean/sd over the 68 villages' households."""
    if not _X:
        raw = {v: raw_household(v) for v in vs}
        for v in vs:
            rm = raw[v]["rooms"].copy(); miss = np.isnan(rm)
            rm[miss] = np.median(rm[~miss]) if (~miss).any() else 1.0
            raw[v]["rooms_imp"] = rm
        # standardised over the 68 analysis villages (features.py's education tertiles use all 75 surveyed villages)
        e = np.concatenate([raw[v]["educ"] for v in vs]); r = np.concatenate([raw[v]["rooms_imp"] for v in vs])
        me, se, mr, sr = e.mean(), e.std(), r.mean(), r.std()
        for v in vs:
            _, cg = features(v); cg = np.asarray(cg, int)
            ed = (raw[v]["educ"] - me) / se; ro = (raw[v]["rooms_imp"] - mr) / sr
            _X[v] = dict(x=np.column_stack([raw[v]["leader"], ed, ro, np.eye(G)[cg]]), ed=ed, ro=ro, cg=cg)
    return _X


def pair_inputs(X, i, j):
    """g input for pairs (i, j): |de|, de sum, |dr|, dr sum, same caste, one-hot caste pair (15)."""
    ed, ro, cg = X["ed"], X["ro"], X["cg"]
    cp = np.array([PID[(min(a, b), max(a, b))] for a, b in zip(cg[i], cg[j])], int)
    return np.column_stack([np.abs(ed[i] - ed[j]), ed[i] + ed[j], np.abs(ro[i] - ro[j]), ro[i] + ro[j],
                            (cg[i] == cg[j]).astype(float), np.eye(len(PAIRS))[cp]])


DX, DP = 3 + G, 5 + len(PAIRS)
NNSHAPES = [("W1h", (DX, HID)), ("b1h", (HID,)), ("w2h", (HID,)), ("W1g", (DP, HID)), ("b1g", (HID,)), ("w2g", (HID,))]
NNSIZE = sum(int(np.prod(s)) for _, s in NNSHAPES)


def nn_unpack(w, xp=np):
    out, k = {}, 0
    for nm, s in NNSHAPES:
        m = int(np.prod(s)); out[nm] = w[k:k + m].reshape(s); k += m
    return out


def nn_init(seed):
    """Hidden layers ~ N(0, 1/fan_in) (seed), output layers 0: the fit starts from the density-only model."""
    rng = np.random.default_rng([seed, 2063])
    p = dict(W1h=rng.normal(0, 1 / np.sqrt(DX), (DX, HID)), b1h=rng.normal(0, 1, HID) * 0.1, w2h=np.zeros(HID),
             W1g=rng.normal(0, 1 / np.sqrt(DP), (DP, HID)), b1g=rng.normal(0, 1, HID) * 0.1, w2g=np.zeros(HID))
    return np.concatenate([p[nm].ravel() for nm, _ in NNSHAPES])


# ---------------- per-cell data ----------------
class Cell:
    """All observed dyads of one (share, rep) over the 68 villages, with test/validation/train labels."""
    def __init__(self, s, rep, vs):
        self.s, self.rep, self.vs = s, rep, vs
        X = nn_inputs(vs)
        self.svs = [SSurvey(v, rep, s) for v in vs]
        self.off = np.r_[0, np.cumsum([S.n for S in self.svs])]
        parts = []
        for jv, (v, S) in enumerate(zip(vs, self.svs)):
            i, j = S.iu[0][S.sp], S.iu[1][S.sp]; m = len(i)
            lab = np.zeros(m, int)
            test = np.random.default_rng([v, rep, 2061]).permutation(m)[:int(np.ceil(0.2 * m - 1e-9))]
            lab[test] = 2
            rest = np.flatnonzero(lab == 0)
            val = rest[np.random.default_rng([v, rep, 2062]).permutation(len(rest))[:int(np.ceil(0.2 * len(rest) - 1e-9))]]
            lab[val] = 1
            parts.append(dict(vi=np.full(m, jv), gi=i + self.off[jv], gj=j + self.off[jv], Xp=S.Xp[S.sp], cp=S.cp[S.sp],
                              P=pair_inputs(X[v], i, j), y=S.A[i, j].astype(float), lab=lab))
        self.d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        self.xh = np.vstack([X[v]["x"] for v in vs])          # household inputs, global index
        self.NT = int(self.off[-1]); self.V = len(vs)


def make_obj(cell, model, sw, sigma, mask):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    d = {k: jnp.asarray(x[mask]) for k, x in cell.d.items() if k != "lab"}
    xh = jnp.asarray(cell.xh); V, NT = cell.V, cell.NT
    free = jnp.array(FREE); nb = len(FREE)
    base = 5 + nb if model == "m3" else NNSIZE
    use_t = sigma > 0

    def eta_and_prior(w):
        alpha, mu = w[:V], w[V]; b = w[V + 1:V + 1 + base]
        lp = -0.5 * jnp.sum((alpha - mu) ** 2) - 0.5 * mu ** 2
        if model == "m3":
            beta, bf = b[:5], b[5:]
            B = jnp.zeros(len(PAIRS)).at[free].set(bf)
            eta = alpha[d["vi"]] + d["Xp"] @ beta + B[d["cp"]]
            lp = lp - 0.5 * jnp.sum(b ** 2)
        else:
            p = nn_unpack(b)
            hh = jnp.tanh(xh @ p["W1h"] + p["b1h"]) @ p["w2h"]
            gg = jnp.tanh(d["P"] @ p["W1g"] + p["b1g"]) @ p["w2g"]
            eta = alpha[d["vi"]] + hh[d["gi"]] + hh[d["gj"]] + gg
            lp = lp - 0.5 * jnp.sum(b ** 2) / sw ** 2
        if use_t:
            th = w[V + 1 + base:]
            eta = eta + th[d["gi"]] + th[d["gj"]]
            lp = lp - 0.5 * jnp.sum(th ** 2) / sigma ** 2
        return eta, lp

    def nlp(w):
        eta, lp = eta_and_prior(w); lam = jnp.exp(eta)
        return -(jnp.sum(d["y"] * jnp.log(-jnp.expm1(-lam)) - (1 - d["y"]) * lam) + lp)
    return jax.jit(jax.value_and_grad(nlp)), base, use_t


def fit(cell, model, sw, sigma, mask, w0):
    from scipy.optimize import minimize
    import jax.numpy as jnp
    f, base, use_t = make_obj(cell, model, sw, sigma, mask)
    w0 = np.asarray(w0, float)
    assert len(w0) == cell.V + 1 + base + (cell.NT if use_t else 0), (model, len(w0))
    r = minimize(lambda w: tuple(np.asarray(t, float) for t in f(jnp.asarray(w))), w0, jac=True, method="L-BFGS-B", options=dict(maxiter=MAXIT))
    g = np.asarray(f(jnp.asarray(r.x))[1])
    return r.x, dict(success=bool(r.success), nit=int(r.nit), fun=float(r.fun), gnorm=float(np.linalg.norm(g)), gmax=float(np.abs(g).max()))


def eta_np(cell, model, w, idx):
    """Linear predictor in numpy for dyads idx (indices into cell.d), including theta when w carries it."""
    d = cell.d; V = cell.V; base = 5 + len(FREE) if model == "m3" else NNSIZE
    alpha = w[:V]; b = w[V + 1:V + 1 + base]
    if model == "m3":
        eta = alpha[d["vi"][idx]] + d["Xp"][idx] @ b[:5] + Bfull(b[5:])[d["cp"][idx]]
    else:
        p = nn_unpack(b); hh = np.tanh(cell.xh @ p["W1h"] + p["b1h"]) @ p["w2h"]
        eta = alpha[d["vi"][idx]] + hh[d["gi"][idx]] + hh[d["gj"][idx]] + np.tanh(d["P"][idx] @ p["W1g"] + p["b1g"]) @ p["w2g"]
    if len(w) > V + 1 + base:
        th = w[V + 1 + base:]; eta = eta + th[d["gi"][idx]] + th[d["gj"][idx]]
    return eta


def ll_on(cell, model, w, mask):
    idx = np.flatnonzero(mask); lam = np.exp(eta_np(cell, model, w, idx)); y = cell.d["y"][idx]
    return float(np.sum(y * np.log(-np.expm1(-lam)) - (1 - y) * lam))


def saved_m3(s, rep):
    z = np.load(os.path.join(SS, f"fits_rep{rep}.npz")); k = f"p{st(s)}_map"
    assert list(z["villages"]) == all_villages()
    return {a: z[f"{k}_{a}"] for a in ("alpha", "mu", "beta", "Bfree")}


def grouped_ll(cell, par):
    B = Bfull(par["Bfree"]); g = 0.0
    for jv, S in enumerate(cell.svs):
        lam = np.exp(par["alpha"][jv] + S.TX @ par["beta"] + B[S.Tc]); g += float(np.sum(S.TY * np.log(-np.expm1(-lam)) - (S.TN - S.TY) * lam))
    return g


def fit_cell(args):
    s, rep = args
    t0 = time.time()
    cell = Cell(s, rep, all_villages()); lab = cell.d["lab"]
    tr, trval, allm, val, test = lab == 0, lab <= 1, np.ones(len(lab), bool), lab == 1, lab == 2
    ref = saved_m3(s, rep); w_ref = np.r_[ref["alpha"], ref["mu"], ref["beta"], ref["Bfree"]]
    out = dict(info={}, val={}, test={}, chosen={}, sec={})
    out["P0a"] = dict(grouped=grouped_ll(cell, ref), dyad=ll_on(cell, "m3", w_ref, allm)); out["P0a"]["absdiff"] = abs(out["P0a"]["grouped"] - out["P0a"]["dyad"])
    W = {}
    # base models on train
    w_dens = np.r_[np.full(cell.V, -2.3), -2.3]
    w_m3cold = np.r_[w_dens, np.zeros(5 + len(FREE))]      # audit item 5: train / train+val m3 fits start cold (no test dyads in the start)
    W["m3|tr"], out["info"]["m3|tr"] = fit(cell, "m3", None, 0.0, tr, w_m3cold)
    for sw in SW:
        best = None
        for seed in INITS:
            w, info = fit(cell, "nn", sw, 0.0, tr, np.r_[w_dens, nn_init(seed)])
            out["info"][f"nn|tr|sw{sw}|init{seed}"] = info
            if best is None or info["fun"] < best[1]["fun"]:
                best = (w, info, seed)
        W[f"nn|tr|sw{sw}"] = best[0]; out["chosen"][f"nn_init_sw{sw}"] = best[2]
        out["val"][f"nn|sw{sw}"] = ll_on(cell, "nn", best[0], val)
    sw_hat = max(SW, key=lambda sw: out["val"][f"nn|sw{sw}"]); out["chosen"]["s_w"] = sw_hat
    W["nn|tr"] = W[f"nn|tr|sw{sw_hat}"]
    # theta grids on train, warm start from the base train fit with theta = 0
    for base in ("m3", "nn"):
        sw = sw_hat if base == "nn" else None
        for sg in SIGMAS:
            if sg == 0:
                w = W[f"{base}|tr"]
            else:
                w, out["info"][f"{base}_theta|tr|sig{sg}"] = fit(cell, base, sw, sg, tr, np.r_[W[f"{base}|tr"], np.zeros(cell.NT)])
            W[f"{base}_theta|tr|sig{sg}"] = w
            out["val"][f"{base}_theta|sig{sg}"] = ll_on(cell, base, w, val)
        out["chosen"][f"sigma_{base}"] = max(SIGMAS, key=lambda sg: out["val"][f"{base}_theta|sig{sg}"])
    # train + validation fits at the chosen hyperparameters (test log-likelihood), then planning fits on all observed dyads
    for stage, mask in (("trval", trval), ("all", allm)):
        prev = "tr" if stage == "trval" else "trval"
        W[f"m3|{stage}"], out["info"][f"m3|{stage}"] = fit(cell, "m3", None, 0.0, mask, w_ref if stage == "all" else w_m3cold)   # all: P0b warm start
        W[f"nn|{stage}"], out["info"][f"nn|{stage}"] = fit(cell, "nn", sw_hat, 0.0, mask, W[f"nn|{prev}"])
        if stage == "all":                                   # Amendment 1: m3 arm = survey-share's saved MAP; the refit is kept for P0b only
            W["m3|refit"] = W["m3|all"]; W["m3|all"] = w_ref
        for base in ("m3", "nn"):
            sg = out["chosen"][f"sigma_{base}"]; sw = sw_hat if base == "nn" else None
            if sg == 0:
                W[f"{base}_theta|{stage}"] = W[f"{base}|{stage}"]
            else:                                            # all-stage m3_theta starts from the saved MAP, theta = 0 (Amendment 1)
                W[f"{base}_theta|{stage}"], out["info"][f"{base}_theta|{stage}"] = fit(cell, base, sw, sg, mask, np.r_[W[f"{base}|{stage}"], np.zeros(cell.NT)])
        if stage == "trval":
            for m in MODELS:
                out["test"][m] = ll_on(cell, m.split("_")[0], W[f"{m}|trval"], test)
    nb = 5 + len(FREE)
    out["P0b_maxabs"] = float(np.max(np.abs(W["m3|refit"] - w_ref)))
    out["n_dyads"] = dict(all=int(len(lab)), train=int(tr.sum()), val=int(val.sum()), test=int(test.sum()))
    out["theta_sd"] = {m: float(np.std(W[f"{m}|all"][cell.V + 1 + (nb if m.startswith("m3") else NNSIZE):])) if out["chosen"][f"sigma_{m.split('_')[0]}"] > 0 else 0.0
                       for m in ("m3_theta", "nn_theta")}
    out["sec"]["total"] = time.time() - t0
    print(tg(s, rep), json.dumps(dict(chosen=out["chosen"], P0a=out["P0a"]["absdiff"], P0b=out["P0b_maxabs"],
                                      max_gnorm=max(i["gnorm"] for i in out["info"].values()), all_success=all(i["success"] for i in out["info"].values()),
                                      sec=round(out["sec"]["total"]))), flush=True)
    return s, rep, {f"{m}": W[f"{m}|all"] for m in MODELS}, out


def run_fit(workers):
    os.makedirs(OUT, exist_ok=True)
    vs = all_villages(); save, js = dict(villages=np.array(vs)), {}
    with get_context("spawn").Pool(workers) as P:
        res = P.map(fit_cell, [(s, rep) for s in SHARES for rep in REPS])
    for s, rep, Wd, out in res:
        for m, w in Wd.items():
            save[f"{m}_{tg(s, rep)}"] = w
        js[tg(s, rep)] = out
    np.savez_compressed(os.path.join(OUT, "fits.npz"), **save)
    json.dump(js, open(os.path.join(OUT, "fits.json"), "w"), indent=1)
    # blinded print: chosen hyperparameters and gate numbers only
    print("chosen:", {k: x["chosen"] for k, x in js.items()})
    print("P0a:", {k: x["P0a"]["absdiff"] for k, x in js.items()})
    print("P0b:", {k: x["P0b_maxabs"] for k, x in js.items()})
    print("all success:", all(i["success"] for x in js.values() for i in x["info"].values()),
          "| max gnorm", round(max(i["gnorm"] for x in js.values() for i in x["info"].values()), 3),
          "| max gnorm of planning fits", round(max(i["gnorm"] for x in js.values() for k, i in x["info"].items() if k.endswith("|all")), 3))


# ---------------- planning job ----------------
def hidden_p(S, X, model, w, jv, off, V):
    """p_ij for all pairs of village jv (upper triangle order), at parameter vector w (theta included if present)."""
    i, j = S.iu; base = 5 + len(FREE) if model == "m3" else NNSIZE
    alpha = w[jv]; b = w[V + 1:V + 1 + base]
    if model == "m3":
        eta = alpha + S.Xp @ b[:5] + Bfull(b[5:])[S.cp]
    else:
        p = nn_unpack(b); hh = np.tanh(X["x"] @ p["W1h"] + p["b1h"]) @ p["w2h"]
        eta = alpha + hh[i] + hh[j] + np.tanh(pair_inputs(X, i, j) @ p["W1g"] + p["b1g"]) @ p["w2g"]
    if len(w) > V + 1 + base:
        th = w[V + 1 + base:][off:off + S.n]; eta = eta + th[i] + th[j]
    return -np.expm1(-np.exp(eta))


def Ek_of(S, p):
    P = np.zeros((S.n, S.n)); P[S.iu] = np.where(~S.sp, p, 0)
    return S.AS.sum(1) + (P + P.T).sum(1)


def scaled_degree(S):
    """Interviewed: observed degree. Uninterviewed: observed ties x (n - 1) / (number of interviewed others)."""
    k = S.seen.sum(); obs = S.AS.sum(1).astype(float)
    return np.where(S.seen, obs, obs * (S.n - 1) / max(k, 1))


def job(args, scores_open=True):
    v, rep = args
    t0 = time.time()
    vs = all_villages(); jv = vs.index(v)
    z = np.load(os.path.join(OUT, "fits.npz")); assert list(z["villages"]) == vs
    old = OLD[(v, rep)]; ab = AB_ROWS.get((v, rep))
    X = nn_inputs(vs)[v]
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
    rnd = old["arms"]["random"]["orders"]
    rs = [scores(x) for x in rnd]
    res["arms"]["random"] = dict(scores={str(K): float(np.mean([x[str(K)] for x in rs])) for K in Ks})
    res["gate"]["R_random_scores_equal"] = all(abs(rs[d][str(K)] - old["arms"]["random"]["scores"][d][str(K)]["mean"]) < 1e-9 for d in range(len(rnd)) for K in Ks)
    res["gate"]["R_random_orders_equal"] = all(rnd[d] == [int(i) for i in np.random.default_rng([v, rep, 2034, d]).permutation(n)[:kmax]] for d in range(len(rnd)))
    rank = lambda x: [int(i) for i in np.argsort(-x, kind="stable")[:kmax]]
    V = len(vs)
    for s in SHARES:
        S = SSurvey(v, rep, s); k = tg(s, rep)
        res["gate"][f"G1_{k}"] = [int(i) for i in np.flatnonzero(S.seen)] == old["seen"][st(s)]
        for m in MODELS:
            ek = Ek_of(S, hidden_p(S, X, m.split("_")[0], z[f"{m}_{k}"], jv, off, V))
            res["arms"][f"{m}_{k}"] = dict(order=rank(ek))
            res["diag"].setdefault(k, {})[f"corr_{m}"] = float(np.corrcoef(ek, deg)[0, 1])
            res["diag"][k][f"eksum_{m}"] = float(ek.sum() / deg.sum())
        sd = scaled_degree(S)
        res["arms"][f"scaled_{k}"] = dict(order=rank(sd)); res["diag"][k]["corr_scaled"] = float(np.corrcoef(sd, deg)[0, 1])
        res["arms"][f"observed_{k}"] = dict(order=rank(S.AS.sum(1)))
        res["gate"][f"R_observed_blind_equal_{k}"] = res["arms"][f"observed_{k}"]["order"] == old["arms"][st(s)]["blind"]["order"]
        if ab is not None and st(s) in ab["A"]:              # diagnostic, not a gate: m3 Ek-rank vs ablation's Ek-rank (saved MAP)
            oa = ab["A"][st(s)]["Ek-rank"]["order"]; om = res["arms"][f"m3_{k}"]["order"]
            res["diag"][k]["ablation_ekrank_sets_equal"] = all(set(oa[:K]) == set(om[:K]) for K in Ks)
    t = time.time()
    for a, d in res["arms"].items():
        if a not in ("oracle", "random"):
            d["scores"] = scores(d["order"])
    res["sec"]["scoring"] = time.time() - t
    res["t"] = time.time() - t0
    if not scores_open:
        for d in res["arms"].values():
            d.pop("scores", None)
        res.pop("empty", None)
        for dd in res["diag"].values():
            for q in [q for q in dd if q.startswith("corr_") or q.startswith("eksum_")]:
                dd.pop(q)
    print(f"v{v} rep{rep} n{n} {res['t']:.0f}s gate={all(res['gate'].values())}", flush=True)
    return res


OLD, AB_ROWS = {}, {}


def _init():
    for r in map(json.loads, open(os.path.join(SS, "jobs.jsonl"))):
        OLD[(r["v"], r["rep"])] = r
    p = os.path.join(AB, "jobs.jsonl")
    if os.path.exists(p):
        for r in map(json.loads, open(p)):
            AB_ROWS[(r["v"], r["rep"])] = r


def _pilot(a):
    return job(a, scores_open=False)


# ---------------- summary ----------------
def reg(r, arm, bi):
    Kk = str(r["Ks"][bi]); Lo = r["arms"]["oracle"]["scores"][Kk]; L0 = r["empty"]
    return (r["arms"][arm]["scores"][Kk] - Lo) / (L0 - Lo)


def summary():
    from summ_budget import vboot
    rows = [json.loads(l) for l in open(os.path.join(OUT, "jobs.jsonl"))]
    fj = json.load(open(os.path.join(OUT, "fits.json")))
    mci = lambda f: (lambda vals: dict(mean=float(np.mean(vals)), se=vboot(rows, f), n=len(vals)))([f(x) for x in rows])
    ARMS = MODELS + ["scaled", "observed"]
    gf = {}
    for r in rows:
        for k, ok in r["gate"].items():
            g = k.split("_s")[0] if k.startswith("G1") or "equal_s" in k else k
            gf[g] = gf.get(g, 0) + int(not ok)
    out = dict(n_jobs=len(rows), gate_failures=gf, regret={}, diff={})
    for bi, b in enumerate(BUDGETS):
        for s in SHARES:
            for a in ARMS:
                out["regret"][f"b{int(100 * b)}|{st(s)}|{a}"] = mci(lambda x, a=a, s=s, bi=bi: reg(x, f"{a}_{tg(s, x['rep'])}", bi))
        out["regret"][f"b{int(100 * b)}|random"] = mci(lambda x, bi=bi: reg(x, "random", bi))
    pairs = [("nn", "m3"), ("m3_theta", "m3"), ("nn_theta", "m3_theta"), ("nn_theta", "nn"), ("m3_theta", "scaled"), ("scaled", "m3"), ("m3", "observed")]
    for s in SHARES:
        for a1, a2 in pairs:
            out["diff"][f"{st(s)}|{a1}-{a2}"] = mci(lambda x, a1=a1, a2=a2, s=s: reg(x, f"{a1}_{tg(s, x['rep'])}", 1) - reg(x, f"{a2}_{tg(s, x['rep'])}", 1))
    corr = {f"{st(s)}|{m}": float(np.mean([x["diag"][tg(s, x["rep"])][f"corr_{m}"] for x in rows])) for s in SHARES for m in MODELS + ["scaled"]}
    out["corr"] = corr
    out["eksum"] = {f"{st(s)}|{m}": float(np.mean([x["diag"][tg(s, x["rep"])][f"eksum_{m}"] for x in rows])) for s in SHARES for m in MODELS}
    out["test_ll"] = {k: x["test"] for k, x in fj.items()}
    out["val"] = {k: x["val"] for k, x in fj.items()}
    out["chosen"] = {k: x["chosen"] for k, x in fj.items()}
    out["theta_sd"] = {k: x["theta_sd"] for k, x in fj.items()}
    out["ablation_ekrank_sets_equal"] = sum(x["diag"][k].get("ablation_ekrank_sets_equal", True) is False for x in rows for k in x["diag"])
    V = {}
    V["NN1"] = dict(cells={k: x["nn"] - x["m3"] for k, x in out["test_ll"].items()}); V["NN1"]["holds"] = all(d > 0 for d in V["NN1"]["cells"].values())
    V["NN2"] = dict(diff=out["diff"]["10|nn-m3"]); V["NN2"]["holds"] = abs(V["NN2"]["diff"]["mean"]) <= 0.01
    V["NN3"] = dict(diff=out["diff"]["10|m3_theta-m3"]); V["NN3"]["holds"] = bool(V["NN3"]["diff"]["mean"] < 0 and -V["NN3"]["diff"]["mean"] > 2 * V["NN3"]["diff"]["se"])
    V["NN4"] = dict(diff=out["diff"]["10|nn_theta-m3_theta"]); V["NN4"]["holds"] = abs(V["NN4"]["diff"]["mean"]) <= 0.01
    V["NN5"] = {st(s): corr[f"{st(s)}|nn"] - corr[f"{st(s)}|m3"] for s in SHARES}; V["NN5"]["holds"] = all(abs(V["NN5"][st(s)]) < 0.02 for s in SHARES)
    out["predictions"] = V
    out["verdicts"] = {k: "SUPPORTED" if v["holds"] else "NOT SUPPORTED" for k, v in V.items()}
    out["hours_cpu"] = float(sum(x["t"] for x in rows) / 3600)
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    L = [f"{k}: {x['mean']:.3f} ({x['se']:.3f})" for k, x in out["regret"].items()] + [f"{k}: {x['mean']:+.3f} ({x['se']:.3f})" for k, x in out["diff"].items()]
    L += [f"corr {k}: {x:.3f}" for k, x in corr.items()] + [f"test_ll {k}: " + json.dumps({m: round(y, 1) for m, y in x.items()}) for k, x in out["test_ll"].items()]
    open(os.path.join(OUT, "summary.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(json.dumps({k: out[k] for k in ("verdicts", "gate_failures", "chosen", "theta_sd", "ablation_ekrank_sets_equal", "hours_cpu")}, indent=1))


def pilot_vs():
    vs = all_villages(); return sorted(vs, key=lambda v: (-len(village(v)[0]), v))[:9]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    c = sys.argv[1]
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 9
    if c == "fit":
        run_fit(w)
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
