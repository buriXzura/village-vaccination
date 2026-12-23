"""Non-Bayesian (and empirical-Bayes) baselines for fixed doses, on the same random surveys, scored like ablation / regression_baseline.
Every method returns a score per household; the top K are vaccinated. Interviewed households keep their known degree.
  scaled    seen ties / share of others interviewed
  reg-seen  linear regression of degree on features + seen ties (regression_baseline.py)
  em        Poisson-gamma sociability model, pooled over villages, maximum marginal likelihood by EM (empirical Bayes)
  logit     logistic regression on observed pairs (features, caste pair, village): seen ties + sum of predicted hidden ties
  gbm       gradient-boosted trees for degree (features, caste, village averages, ties to other interviewees)
  svd-r     low-rank completion of the adjacency matrix (iterated truncated SVD), r in 1, 2, 4
  M4-rank   the full model's posterior expected degree, ranked the same way (like-for-like comparison)
python nonbayes_baselines.py [workers] -> results/nonbayes/{jobs.jsonl,summary.json}. Exploratory, no prereg (2026-12-22)."""
import os, sys, json, time
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[_k] = "1"
from multiprocessing import get_context
import numpy as np
from scipy.special import digamma, polygamma
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "cascade"))
from run_budget import draws, NSCORE, BUDGETS  # noqa: E402
from survey_share import SSurvey, OUT as SS_OUT  # noqa: E402
from common import live_edges, cascade_sizes  # noqa: E402
from vmodel import village, kappa  # noqa: E402
from run3 import all_villages  # noqa: E402
from regression_baseline import predictions  # noqa: E402
OUT = os.path.join(HERE, "results", "nonbayes"); SH = ("5", "10", "20"); VS = all_villages()


def base(s):
    c = s.AS.sum(1).astype(float); e = np.where(s.seen, 1.0, s.seen.sum() / (s.n - 1)); return c, e


def em(S, iters=200):
    c = np.concatenate([base(S[v])[0] for v in VS]); e = np.concatenate([base(S[v])[1] for v in VS])
    vi = np.concatenate([np.full(S[v].n, j) for j, v in enumerate(VS)]); Z = np.vstack([S[v].Z for v in VS]).astype(float)
    X = np.column_stack([np.eye(len(VS))[vi], Z]); w = np.r_[np.full(len(VS), np.log(9.0)), np.zeros(Z.shape[1])]; r = 5.0; ll0 = -np.inf
    from scipy.special import gammaln
    for it in range(iters):
        mu = np.exp(X @ w)
        ll = float(np.sum(gammaln(r + c) - gammaln(r) + r * np.log(r / (r + e * mu)) + c * np.log(e * mu / (r + e * mu))))
        assert ll >= ll0 - 1e-6 * abs(ll), "EM likelihood fell"
        if ll - ll0 < 1e-6: break
        ll0 = ll
        u = (r + c) / (r + e * mu); lu = digamma(r + c) - np.log(r + e * mu)                       # E step
        for _ in range(5):                                                                        # M step: Poisson regression
            m = u * e * np.exp(X @ w); w = w + np.linalg.solve((X * m[:, None]).T @ X + 1e-8 * np.eye(X.shape[1]), X.T @ (c - m))
        k = np.mean(lu - u) + 1
        for _ in range(50):                                                                       # M step: log r - psi(r) + k = 0
            r = max(r - (np.log(r) - digamma(r) + k) / (1 / r - polygamma(1, r)), r / 2)
    mu = np.exp(X @ w); u = (r + c) / (r + e * mu); sc = c + (1 - e) * mu * u
    return {v: sc[vi == j] for j, v in enumerate(VS)}, dict(r=float(r), sd_log_equiv=float(np.sqrt(polygamma(1, r))), iters=it)


def logit(S):
    from sklearn.linear_model import LogisticRegression
    from scipy.sparse import csr_matrix, hstack
    def feat(s, j, m):
        k = int(m.sum()); o = np.arange(k)
        return hstack([csr_matrix(s.Xp[m].astype(float)), csr_matrix((np.ones(k), (o, s.cp[m])), shape=(k, 15)), csr_matrix((np.ones(k), (o, np.full(k, j))), shape=(k, len(VS)))]).tocsr()
    from scipy.sparse import vstack
    X = vstack([feat(S[v], j, S[v].sp) for j, v in enumerate(VS)]); y = np.concatenate([S[v].A[S[v].iu][S[v].sp] for v in VS])
    f = LogisticRegression(C=1.0, max_iter=2000).fit(X, y); out = {}
    for j, v in enumerate(VS):
        s = S[v]; h = ~s.sp; P = np.zeros((s.n, s.n)); q = np.zeros(len(h)); q[h] = f.predict_proba(feat(s, j, h))[:, 1]; P[s.iu] = q
        out[v] = s.AS.sum(1) + (P + P.T).sum(1)
    return out


def gbm(S):
    from sklearn.ensemble import HistGradientBoostingRegressor
    def feat(s):
        d = s.A.sum(1); m = s.seen.sum(); f = []
        for i in range(s.n):
            o = s.seen.copy(); o[i] = False; k = max(o.sum(), 1)
            f.append(np.r_[s.Z[i], np.eye(5)[s.c[i]], s.n, d[o].mean(), s.A[i, o].sum() / k * (s.n - 1)])     # only interviewees' rows used
        return np.array(f)
    F = {v: feat(S[v]) for v in VS}
    f = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=20, random_state=0, loss="poisson")
    f.fit(np.vstack([F[v][S[v].seen] for v in VS]), np.concatenate([S[v].A.sum(1)[S[v].seen] for v in VS]).astype(float))
    return {v: np.where(S[v].seen, S[v].A.sum(1), f.predict(F[v])) for v in VS}


def svd(s, r):
    O = s.O; X = np.where(O, s.A, 0).astype(float); M = np.where(O, X, X[O].mean()); np.fill_diagonal(M, 0)
    for _ in range(200):
        w, U = np.linalg.eigh(M); k = np.argsort(-np.abs(w))[:r]; L = np.clip((U[:, k] * w[k]) @ U[:, k].T, 0, 1); N = np.where(O, X, L); np.fill_diagonal(N, 0)
        if np.abs(N - M).max() < 1e-4: break
        M = N
    return N.sum(1)


def scores(rep, st):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        S = {v: SSurvey(v, rep, float(st) / 100) for v in VS}; P = {}
        P["scaled"] = {v: base(S[v])[0] / base(S[v])[1] for v in VS}
        P["reg-seen"] = {v: x["reg-seen"] for v, x in predictions(rep, st)[0].items()}
        T = time.time(); tick = lambda m: print(rep, st, m, f"{time.time()-T:.0f}s", flush=True)
        P["em"], info = em(S); tick("em"); P["logit"] = logit(S); tick("logit"); P["gbm"] = gbm(S); tick("gbm")
        for r in (1, 2, 4): P[f"svd-{r}"] = {v: svd(S[v], r) for v in VS}
        tick("svd")
        from m4_fill import nuts_path
        from m4 import m4_worlds
        z = np.load(nuts_path(float(st) / 100, rep)); z = {q: z[q] for q in ("alpha", "Bv_free", "beta", "theta", "off")}
        P["M4-rank"] = {v: m4_worlds(S[v], z, j, "full", np.random.default_rng(0))[1] for j, v in enumerate(VS)}
    return P, info


def job(a):
    v, rep, P = a; A, _ = village(v); n = len(A); Ks = [int(np.ceil(b * n)) for b in BUDGETS]
    Us, Ss = draws(n, NSCORE, max(2, int(round(0.03 * n))), np.random.default_rng([v, rep, 10, 2])); LE = live_edges(A[None].astype(float), Us, 1.0 / (kappa(A) - 1))
    r = dict(v=v, rep=rep, Ks=Ks, arms={}, corr={}, empty=float(cascade_sizes(LE, Ss, n, []).mean())); d = A.sum(1)
    for key, x in P.items():
        o = [int(i) for i in np.argsort(-x, kind="stable")[:max(Ks)]]
        r["arms"][key] = {str(K): float(cascade_sizes(LE, Ss, n, o[:K]).mean()) for K in Ks}; r["corr"][key] = float(np.corrcoef(x, d)[0, 1])
    return r


def fit_task(a):
    return a, scores(*a)


def main(w):
    os.makedirs(OUT, exist_ok=True); t = time.time(); ctx = get_context("spawn")
    with ctx.Pool(w) as pool:
        F = dict(pool.map(fit_task, [(r, s) for r in (0, 1) for s in SH], chunksize=1)); print(f"fits {time.time()-t:.0f}s", flush=True)
        rows = pool.map(job, [(v, r, {f"{s}|{m}": x[v] for s in SH for m, x in F[(r, s)][0].items()}) for r in (0, 1) for v in VS], chunksize=2)
    with open(os.path.join(OUT, "jobs.jsonl"), "w") as f: f.writelines(json.dumps(r) + "\n" for r in rows)
    ss = {(r["v"], r["rep"]): r for r in map(json.loads, open(os.path.join(SS_OUT, "jobs.jsonl")))}; L = {}
    fill = {(r["v"], r["rep"], str(int(round(100 * r["share"])))): r["fd"]["scores"] for r in map(json.loads, open(os.path.join(HERE, "results/m4_fill/jobs.jsonl"))) if r["arm"] == "M4-NUTS"}
    fill.update({(r["v"], r["rep"], "20"): r["fd"]["scores"] for r in map(json.loads, open(os.path.join(HERE, "results/m4/jobs_full.jsonl")))})
    bad = sum(abs(r["empty"] - ss[(r["v"], r["rep"])]["empty"]["mean"]) > 1e-12 for r in rows)
    for r in rows:
        o = ss[(r["v"], r["rep"])]
        for bi, K in enumerate(map(str, r["Ks"])):
            lo = o["arms"]["oracle"]["scores"][K]["mean"]; g = lambda x: (x - lo) / (o["empty"]["mean"] - lo)
            A_ = {k: x[K] for k, x in r["arms"].items()}; A_.update({f"{s}|M4-greedy": fill[(r["v"], r["rep"], s)][K] for s in SH})
            for k, x in A_.items(): L.setdefault(f"b{int(BUDGETS[bi]*100)}|{k}", []).append(g(x))
    n = len(VS); B = np.random.default_rng(0).integers(0, n, (2000, n)); vb = lambda x: float((np.array(x).reshape(2, n).mean(0))[B].mean(1).std())
    S = {}
    for k, x in L.items():
        b, s, m = k.split("|"); S[k] = dict(mean=float(np.mean(x)), se=vb(x), **{f"minus_{q}": (float(np.mean(np.array(x) - L[f"{b}|{s}|{q}"])), vb(np.array(x) - L[f"{b}|{s}|{q}"])) for q in ("M4-greedy", "M4-rank")})
    json.dump(dict(gate_empty_mismatch=bad, regret=S, em={f"{k}": v[1] for k, v in F.items()}, corr={k: float(np.mean([r["corr"][k] for r in rows])) for k in rows[0]["corr"]}), open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print("L(empty) mismatches", bad, {k: v[1] for k, v in F.items()})
    for b in ("b5", "b10"):
        for m in dict.fromkeys(k.split("|")[2] for k in L): print(b, f"{m:10s}", "  ".join(f"{s}%: {S[f'{b}|{s}|{m}']['mean']:.3f} (d {S[f'{b}|{s}|{m}']['minus_M4-greedy'][0]:+.3f} se {S[f'{b}|{s}|{m}']['minus_M4-greedy'][1]:.3f})" for s in SH))
    print(f"{time.time()-t:.0f}s")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
