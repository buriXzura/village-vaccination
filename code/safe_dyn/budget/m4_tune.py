"""Run A of ideas/spec-m4-tune-thompson-2026-12-22.md: hyperparameters of the full model (M4) by held-out interviewees.
python m4_tune.py fit <share> <rep> <s_a> <s_t> <s_s> [fixed sigma]  | queue <i> <of> [grid20|grid10|profile ...] | summary"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import m4  # noqa: E402
from m4 import data, diagnostics  # noqa: E402
from m3 import FREE, PAIRS, Bfull  # noqa: E402
from hyper import holdout, score_pairs  # noqa: E402
from survey_share import SSurvey  # noqa: E402
from run3 import all_villages  # noqa: E402
OUT = os.path.join(HERE, "results", "m4_tune")
BASE = (1.0, 0.5, 0.5)
GRID = [BASE, (0.5, .5, .5), (2.0, .5, .5), (1.0, .25, .5), (1.0, 1.0, .5), (1.0, .5, .25), (1.0, .5, 1.0)]
PROFILE = [0.0, 0.2, 0.35, 0.5, 0.7]


def model_fn(h, fixed=None):
    sa, st, ss = h

    def make(d, kind):
        import jax.numpy as jnp
        import numpyro, numpyro.distributions as dist
        V, NT, NF = d["V"], d["NT"], len(FREE)
        vi, X, c, Y, gi, gj = (jnp.asarray(d[k]) for k in ("vi", "X", "c", "Y", "gi", "gj"))
        free = jnp.array(FREE)

        def model():
            mu = numpyro.sample("mu", dist.Normal(0.0, 1.0))
            alpha = numpyro.sample("alpha", dist.Normal(mu, sa).expand([V]).to_event(1))
            beta = numpyro.sample("beta", dist.Normal(0.0, 1.0).expand([5]).to_event(1))
            bf = numpyro.sample("Bfree", dist.Normal(0.0, 1.0).expand([NF]).to_event(1))
            tau = numpyro.sample("tau_B", dist.HalfNormal(st))
            eps = numpyro.sample("eps_B", dist.Normal(0.0, 1.0).expand([V, NF]).to_event(2))
            Bv = jnp.zeros((V, len(PAIRS))).at[:, free].set(bf[None, :] + tau * eps)
            eta = alpha[vi] + X @ beta + Bv[vi, c]
            if fixed != 0.0:
                sig = numpyro.sample("sigma_th", dist.HalfNormal(ss)) if fixed is None else fixed
                u = numpyro.sample("u_th", dist.Normal(0.0, 1.0).expand([NT]).to_event(1))
                eta = eta + sig * u[gi] + sig * u[gj]
            lam = jnp.exp(eta)
            numpyro.factor("lik", jnp.sum(Y * jnp.log(-jnp.expm1(-lam)) - (1 - Y) * lam))
        return model
    return make


def name(s, rep, h, fixed):
    return f"s{int(round(100*s))}_rep{rep}_" + "_".join(f"{x:g}" for x in h) + ("" if fixed is None else f"_fix{fixed:g}")


def fit(s, rep, h, fixed=None, warmup=500, samples=500):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name(s, rep, h, fixed) + ".json")
    if os.path.exists(p):
        return
    t = time.time()
    vs = all_villages(); full = [SSurvey(v, rep, s) for v in vs]; tr, masks = [], []
    for v, S in zip(vs, full):
        kept, held = holdout(S, 0.2, [v, rep, 2092, int(100 * s)])
        tr.append(SSurvey(v, rep, None, seen=kept)); masks.append(score_pairs(S, kept, held))
    d = data(tr, "full")
    m4.model_fn = model_fn(h, fixed)                      # run_nuts looks the model up in m4's namespace
    smp, info = m4.run_nuts(d, "full", seed=4000 + rep, warmup=warmup, samples=samples)
    dg = diagnostics(smp)
    f = {k: v.reshape(-1, *v.shape[2:]) for k, v in smp.items()}
    ix = np.linspace(0, len(f["mu"]) - 1, min(400, len(f["mu"]))).astype(int)
    ll_v, n_v = [], []
    for j, (S, m) in enumerate(zip(full, masks)):
        i, k = S.iu[0][m], S.iu[1][m]; y = S.A[i, k]; o = int(d["off"][j])
        Bf = f["Bfree"][ix] + f["tau_B"][ix, None] * f["eps_B"][ix, j]
        eta = f["alpha"][ix, j][:, None] + f["beta"][ix] @ S.Xp[m].T + np.array([Bfull(b) for b in Bf])[:, S.cp[m]]
        if fixed != 0.0:
            sig = f["sigma_th"][ix] if fixed is None else np.full(len(ix), fixed)
            th = sig[:, None] * f["u_th"][ix][:, o:o + S.n]; eta = eta + th[:, i] + th[:, k]
        lam = np.exp(eta); lik = np.where(y > 0, -np.expm1(-lam), np.exp(-lam)).mean(0)
        ll_v.append(float(np.log(lik).sum())); n_v.append(int(m.sum()))
    q = lambda x: [float(z) for z in np.quantile(x, [.1, .5, .9])]
    json.dump(dict(s=s, rep=rep, h=list(h), fixed=fixed, ll=sum(ll_v), ll_v=ll_v, n_pairs=sum(n_v), villages=[int(v) for v in vs],
                   diag=dg, divergences=info["divergences"], tau_B=q(f["tau_B"]), sigma_th=q(f["sigma_th"]) if "sigma_th" in f else fixed,
                   minutes=(time.time() - t) / 60), open(p, "w"))
    print(name(s, rep, h, fixed), f"{(time.time()-t)/60:.1f} min, div {info['divergences']}, diag pass {dg['pass']}", flush=True)


def tasks(b):
    if b == "profile":
        return [(0.2, r, BASE, x) for r in (0, 1) for x in PROFILE]
    return [({"grid20": 0.2, "grid10": 0.1}[b], r, h, None) for r in (0, 1) for h in GRID]


def summary():
    R = {}
    for fn in os.listdir(OUT):
        if fn.startswith("s") and fn != "summary.json":
            r = json.load(open(os.path.join(OUT, fn))); R[(r["s"], r["rep"], tuple(r["h"]), r["fixed"])] = r
    m3 = {(r["s"], r["rep"]): r for r in map(json.loads, open(os.path.join(HERE, "results", "hyper", "grid.jsonl")))
          if r["scheme"] == "heldint" and r["h"] == [1.0, 1.0, 1.0]}
    out = {}
    for s in (0.2, 0.1):
        if not all((s, r, BASE, None) in R for r in (0, 1)):
            continue
        base = [R[(s, r, BASE, None)] for r in (0, 1)]
        assert all(b["n_pairs"] == m3[(s, r)]["n_pairs"] for r, b in enumerate(base)), "held-out pairs differ from hyper.py"
        o = out[str(s)] = dict(M4_base=sum(b["ll"] for b in base), M3_MAP=sum(m3[(s, r)]["ll"] for r in (0, 1)), n_pairs=sum(b["n_pairs"] for b in base), rows={})
        o["M4_minus_M3_by_rep"] = [b["ll"] - m3[(s, r)]["ll"] for r, b in enumerate(base)]
        for h, fx in [(h, None) for h in GRID] + [(BASE, x) for x in PROFILE]:
            if all((s, r, h, fx) in R for r in (0, 1)):
                rr = [R[(s, r, h, fx)] for r in (0, 1)]
                dv = sum(np.array(a["ll_v"]) - np.array(b["ll_v"]) for a, b in zip(rr, base))
                o["rows"][f"{h}" + ("" if fx is None else f" fixed {fx}")] = dict(
                    diff=float(dv.sum()), se=float(dv.std(ddof=1) * np.sqrt(len(dv))), sigma=[a["sigma_th"] for a in rr], tau=[a["tau_B"][1] for a in rr],
                    divergences=sum(a["divergences"] for a in rr), diag_pass=[a["diag"]["pass"] for a in rr])
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "fit":
        a = sys.argv[2:]; fit(float(a[0]), int(a[1]), tuple(map(float, a[2:5])), float(a[5]) if len(a) > 5 else None)
    elif c == "queue":
        i, of = int(sys.argv[2]), int(sys.argv[3])
        T = [t for b in sys.argv[4:] for t in tasks(b)]
        for t in T[i::of]:
            fit(*t)
    else:
        summary()
