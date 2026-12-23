"""Addendum checks C1-C4 (ideas/spec-budget-M3-addendum-2026-12-02.md; prereg.json block "addendum_2026-12-02").
python addendum.py post [workers]   per job: zeta_bar, blind-arm scores (C3), unsurveyed shares (C1), degree gap + bound (C2),
                                    Jaccard (C4) -> results/budget_M3/addendum_jobs.jsonl
python addendum.py summ             -> results/budget_M3/addendum_summary.json
Everything is recomputed from the run's seeds; no planner job is re-run."""
import os, sys, json
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_budget import OUT, ARMS, BUDGETS, NSCORE, draws, param_draws  # noqa: E402
from m3 import VSurvey  # noqa: E402
from common import live_edges, cascade_sizes  # noqa: E402
from summ_budget import vboot  # noqa: E402

MODEL = ["MAP", "VI", "NUTS"]
NB = 2000


def hidden_deg(s, pars):
    """Posterior mean hidden degree per household (0 for interviewees) and its per-draw values."""
    hid = ~s.sp
    E = np.zeros((len(pars), s.n))
    for m, (al, be, B) in enumerate(pars):
        p = -np.expm1(-np.exp(s.eta_pairs(al, be, B))) * hid
        np.add.at(E[m], s.iu[0], p)
        np.add.at(E[m], s.iu[1], p)
    return E.mean(0)


def topk(score, K):
    return [int(i) for i in np.argsort(-score, kind="stable")[:K]]


def post(row):
    v, rep, R = row["v"], row["rep"], row["R"]
    z = np.load(os.path.join(OUT, f"fits_rep{rep}.npz"))
    j = list(z["villages"]).index(v)
    s = VSurvey(v, rep)
    A, n, seen = s.A, s.n, s.seen
    D = A.sum(1)
    obs = s.AS.sum(1)                      # D_i for interviewees, O_i for others
    Ks = row["Ks"]
    K10 = Ks[1]
    thr = 0.25 * n
    out = dict(v=v, rep=rep, R=R, n=n, Ks=Ks, n_interviewed=int(seen.sum()))
    # true-A cascades, identical to the job's scoring draws
    Us, Ss = draws(n, NSCORE, row["n_seeds"], np.random.default_rng([v, rep, int(10 * R), 2]))
    LEt = live_edges(A[None].astype(float), Us, row["p"])
    e = cascade_sizes(LEt, Ss, n, [])
    big = e > thr
    out["zeta_bar"] = float(e[big].mean() / n) if big.any() else None
    out["pbad_empty"] = float(big.mean())
    # C3: attribute-blind arm
    blind = topk(obs, max(Ks))
    out["blind"] = {str(K): dict(mean=float(x.mean()), bad=float(np.mean(x > thr))) for K in Ks
                    for x in [cascade_sizes(LEt, Ss, n, blind[:K])]}
    # C1: share of each plan that is non-interviewees
    out["C1"] = {a: {o: {str(K): float(np.mean(~seen[row["arms"][a][o]["order"][:K]])) for K in Ks} for o in ("mean", "bad")}
                 for a in ARMS}
    out["C1"]["blind"] = {str(K): float(np.mean(~seen[blind[:K]])) for K in Ks}
    # C4: Jaccard of the 10% sets of the 'mean' and 'bad' runs
    out["jaccard10"] = {a: (lambda x, y: len(x & y) / len(x | y))(set(row["arms"][a]["mean"]["order"][:K10]),
                                                                 set(row["arms"][a]["bad"]["order"][:K10])) for a in ARMS}
    # C2: degree gap (no cascades) and the Theorem E bound
    topD = float(np.sort(D)[::-1][:K10].sum())
    Tz = len(np.unique(np.column_stack([s.Z, s.c]), axis=0))
    N = int((~seen).sum())
    out["C2"] = {"T_household_types": Tz, "N_noninterviewed": N}
    for ai, a in enumerate(ARMS):
        if a not in MODEL:
            continue
        Ek = hidden_deg(s, param_draws(z, a, j, np.random.default_rng([v, rep, 14, ai])))
        Sh = obs + Ek
        g = topD - float(D[topk(Sh, K10)].sum())
        mmax = float(Ek[~seen].max()) if N else 0.0
        if a == "NUTS":
            sa = float(z["nuts_alpha"][:, j].std())
            sg = float(max(z["nuts_beta"].std(0).max(), z["nuts_Bfree"].std(0).max()))
        elif a == "VI":
            sa = float(z["vi_scale_alpha"][j])
            sg = float(max(z["vi_scale_beta"].max(), z["vi_scale_Bfree"].max()))
        else:
            sa = sg = 0.0
        e3 = K10 * (np.sqrt(2 * mmax * np.log(N)) + np.log(N) / 3) if N > 1 else 0.0
        e4 = K10 * mmax * (sa + sg * np.sqrt(2 * np.log(2 * Tz)))
        out["C2"][a] = dict(g=g, bound=float(e3 + e4), e3=float(e3), e4=float(e4), m_max=mmax, sigma_alpha=sa, sigma_glob=sg)
    out["C2"]["blind_g"] = topD - float(D[blind[:K10]].sum())
    print(f"v{v} rep{rep} R{R}", flush=True)
    return out


def run_post(workers):
    rows = [json.loads(l) for l in open(os.path.join(OUT, "jobs.jsonl"))]
    pp = os.path.join(OUT, "addendum_jobs.jsonl")
    done = {(r["v"], r["rep"], r["R"]) for r in map(json.loads, open(pp))} if os.path.exists(pp) else set()
    todo = sorted([r for r in rows if (r["v"], r["rep"], r["R"]) not in done], key=lambda r: -r["n"])
    with Pool(workers) as pool:
        for r in pool.imap_unordered(post, todo):
            with open(pp, "a") as fh:
                fh.write(json.dumps(r) + "\n")


def mci(rows, f):
    vals = [f(r) for r in rows]
    ok = [x for x in vals if x is not None]
    m, se = float(np.mean(ok)), vboot(rows, f)
    return dict(mean=m, se=se, ci=[m - 1.96 * se, m + 1.96 * se], n=len(ok))


def summ():
    J = {(r["v"], r["rep"], r["R"]): r for r in map(json.loads, open(os.path.join(OUT, "jobs.jsonl")))}
    X = [json.loads(l) for l in open(os.path.join(OUT, "addendum_jobs.jsonl"))]
    assert len(X) == len(J), (len(X), len(J))
    for x in X:
        x["job"] = J[(x["v"], x["rep"], x["R"])]
    S = {}
    loss_key = {"a": ("mean", "mean"), "b": ("bad", "bad")}

    def L(x, arm, loss, K):
        o, k = loss_key[loss]
        if arm == "blind":
            return x["blind"][K][k]
        return x["job"]["arms"][arm][o]["scores"][K][k]

    def reg(x, arm, loss, bi):
        K = str(x["Ks"][bi]); k = loss_key[loss][1]
        lo = L(x, "oracle", loss, K); den = x["job"]["empty"][k] - lo
        return None if den <= 0 else (L(x, arm, loss, K) - lo) / den

    for R in (1.0, 1.2):
        U = [x for x in X if x["R"] == R]
        # C1
        c1 = {}
        for arm in ARMS + ["blind"]:
            for loss, o in (("a", "mean"), ("b", "bad")):
                for bi, b in enumerate(BUDGETS):
                    f = (lambda x, bi=bi: x["C1"]["blind"][str(x["Ks"][bi])]) if arm == "blind" else \
                        (lambda x, arm=arm, o=o, bi=bi: x["C1"][arm][o][str(x["Ks"][bi])])
                    c1[f"{arm}|{loss}|b{b}"] = mci(U, f)
        d15_5 = mci(U, lambda x: x["C1"]["NUTS"]["mean"][str(x["Ks"][2])] - x["C1"]["NUTS"]["mean"][str(x["Ks"][0])])
        c1["NUTS|a|share15_minus_share5"] = d15_5
        c1["holds"] = bool(c1["NUTS|a|b0.1"]["ci"][0] > 0 and c1["NUTS|a|b0.15"]["mean"] > c1["NUTS|a|b0.05"]["mean"])
        S[f"C1|R{R}"] = c1
        # C2
        c2 = {a: dict(g=mci(U, lambda x, a=a: x["C2"][a]["g"]), bound=mci(U, lambda x, a=a: x["C2"][a]["bound"]),
                      e3=float(np.mean([x["C2"][a]["e3"] for x in U])), e4=float(np.mean([x["C2"][a]["e4"] for x in U])))
              for a in MODEL}
        c2["blind_g"] = mci(U, lambda x: x["C2"]["blind_g"])
        c2["holds"] = bool(c2["NUTS"]["g"]["mean"] <= c2["NUTS"]["bound"]["mean"])
        S[f"C2|R{R}"] = c2
        # C3
        c3 = {}
        for loss in ("a", "b"):
            for bi, b in enumerate(BUDGETS):
                c3[f"blind|{loss}|b{b}"] = mci(U, lambda x, loss=loss, bi=bi: reg(x, "blind", loss, bi))
                c3[f"blind_minus_NUTS|{loss}|b{b}"] = mci(U, lambda x, loss=loss, bi=bi: None if reg(x, "NUTS", loss, bi) is None
                                                         else reg(x, "blind", loss, bi) - reg(x, "NUTS", loss, bi))
        c3["holds"] = bool(c3["blind_minus_NUTS|a|b0.1"]["mean"] >= 0)
        c3["diff_larger_at_15_than_5"] = bool(c3["blind_minus_NUTS|a|b0.15"]["mean"] > c3["blind_minus_NUTS|a|b0.05"]["mean"])
        S[f"C3|R{R}"] = c3
        # C4
        c4 = {a: mci(U, lambda x, a=a: x["jaccard10"][a]) for a in ARMS}

        def gap(x, arm, loss):
            K = str(x["Ks"][1])
            return L(x, arm, loss, K) - L(x, "oracle", loss, K)
        for a in MODEL + ["observed"]:
            ga = [gap(x, a, "a") for x in U]; gb = [gap(x, a, "b") for x in U]
            ratios = [p / q for p, q in zip(ga, gb) if abs(q) > 1e-9]
            c4[f"{a}|gaps"] = dict(gap_a=float(np.mean(ga)), gap_b=float(np.mean(gb)),
                                   ratio_of_means=float(np.mean(ga) / np.mean(gb)) if abs(np.mean(gb)) > 1e-12 else None,
                                   median_job_ratio=float(np.median(ratios)) if ratios else None, n_ratio=len(ratios))
        zb = [x["zeta_bar"] for x in U if x["zeta_bar"] is not None]
        c4["two_zeta_bar_n"] = dict(mean=float(np.mean([2 * x["zeta_bar"] * x["n"] for x in U if x["zeta_bar"] is not None])),
                                    zeta_bar_mean=float(np.mean(zb)), n=len(zb))
        c4["pbad_empty_mean"] = float(np.mean([x["pbad_empty"] for x in U]))
        c4["holds"] = bool(c4["NUTS"]["mean"] >= 0.6)
        S[f"C4|R{R}"] = c4
    for k in ("C1", "C2", "C3", "C4"):
        S[k] = "SUPPORTED" if all(S[f"{k}|R{R}"]["holds"] for R in (1.0, 1.2)) else "NOT SUPPORTED"
    json.dump(S, open(os.path.join(OUT, "addendum_summary.json"), "w"), indent=1)
    print({k: S[k] for k in ("C1", "C2", "C3", "C4")})


if __name__ == "__main__":
    if sys.argv[1] == "post":
        run_post(int(sys.argv[2]) if len(sys.argv) > 2 else 9)
    else:
        summ()
