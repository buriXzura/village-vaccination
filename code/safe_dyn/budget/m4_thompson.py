"""Run B of ideas/spec-m4-tune-thompson-2026-12-22.md: Thompson-sampling interviews under M4. Compared with m4_adaptive's random and hub-first.
python m4_thompson.py gate | chain <rep> | jobs <workers> [10 20] | summary"""
import os, sys, json, time
from multiprocessing import get_context
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import m4, m4_adaptive as MA  # noqa: E402
from m4 import m4_worlds  # noqa: E402
from m4_fill import fd_path, nuts_path, ssjob  # noqa: E402
from adaptive import TARGETS, CHECK, size, OUT as AD_OUT  # noqa: E402
from survey_share import SSurvey  # noqa: E402
from vmodel import village  # noqa: E402
from run3 import all_villages  # noqa: E402
OUT = os.path.join(HERE, "results", "m4_thompson")
_rn = m4.run_nuts
MA.run_nuts = lambda d, kind, seed: _rn(d, kind, seed, warmup=500, samples=500)      # half-length chains (spec)


def fp(k, rep):
    return os.path.join(OUT, f"fit_r{k}_rep{rep}.npz")


def pick(v, rep, j, z, seen, k, rule="thompson"):
    S = SSurvey(v, rep, None, seen=seen); b = size(TARGETS[k], S.n) - len(seen); used = set(seen)
    _, Ek, hid = m4_worlds(S, z, j, "full", np.random.default_rng([v, rep, 14, 1, k]))
    if rule == "hub-first":
        return [int(i) for i in np.argsort(-Ek, kind="stable") if i not in used][:b]
    rng = np.random.default_rng([v, rep, 2200, k]); new = []
    for _ in range(b):
        e = S.AS.sum(1) + hid[rng.integers(len(hid))]
        i = next(int(i) for i in np.argsort(-e, kind="stable") if int(i) not in used)
        new.append(i); used.add(i)
    return new


def gate():
    """hub-first mode reproduces m4_adaptive's round-1 picks from the same stored fit."""
    vs = all_villages(); bad = 0
    for rep in (0, 1):
        z = MA.loadz(nuts_path(0.05, rep)); c = json.load(open(os.path.join(MA.OUT, f"chain_hub-first_rep{rep}.json")))["added"]
        for j, v in enumerate(vs):
            s0 = [int(i) for i in np.flatnonzero(SSurvey(v, rep, 0.05).seen)]
            bad += pick(v, rep, j, z, s0, 1, "hub-first") != c[f"{v}|1"]
    print("round-1 hub-first mismatches:", bad, "of 136")


def chain(rep):
    os.makedirs(OUT, exist_ok=True); vs = all_villages()
    seen = {v: [int(i) for i in np.flatnonzero(SSurvey(v, rep, 0.05).seen)] for v in vs}
    for k in range(1, len(TARGETS)):
        z = MA.loadz(nuts_path(0.05, rep) if k == 1 else fp(k - 1, rep)); assert list(z["villages"]) == vs
        for j, v in enumerate(vs):
            seen[v] = seen[v] + pick(v, rep, j, z, seen[v], k)
        json.dump({str(v): seen[v] for v in vs}, open(os.path.join(OUT, f"seen_r{k}_rep{rep}.json"), "w"))
        if not MA.done_fit(fp(k, rep), sum(map(len, seen.values()))):
            t = time.time(); r = MA.fit_nuts([SSurvey(v, rep, None, seen=seen[v]) for v in vs], fp(k, rep), 5000 + 100 * rep + k)
            print(f"rep{rep} r{k} {(time.time()-t)/60:.1f} min div {r['nuts']['divergences']} pass {r['diag']['pass']}", flush=True)


def job(a):
    v, rep, lab = a; k = {l: q for q, (l, _) in CHECK.items()}[lab]; wt = CHECK[k][1]
    seen = json.load(open(os.path.join(OUT, f"seen_r{k}_rep{rep}.json")))[str(v)]
    S = SSurvey(v, rep, None, seen=seen); z = MA.loadz(fp(k, rep)); j = list(z["villages"]).index(v)
    W, Ek, _ = m4_worlds(S, z, j, "full", np.random.default_rng([v, rep, 13, wt]))
    fd, _ = fd_path(S, W, Ek, v, rep)
    d = S.A.sum(1); n5 = int(SSurvey(v, rep, 0.05).seen.sum())
    return dict(v=v, rep=rep, cp=lab, seen=seen, **fd, gate=abs(fd["empty"] - ssjob(v, rep)["empty"]["mean"]) < 1e-12,
                rel_deg_added=float(d[seen[n5:]].mean() / d.mean()))


def summary():
    from summ_budget import vboot
    T = {(r["v"], r["rep"], r["cp"]): r for r in map(json.loads, open(os.path.join(OUT, "jobs.jsonl")))}
    m = {(r["v"], r["rep"]): r for r in map(json.loads, open(os.path.join(MA.OUT, "jobs.jsonl")))}
    a = {(r["v"], r["rep"]): r for r in map(json.loads, open(os.path.join(AD_OUT, "jobs.jsonl")))}
    out = dict(gate_failures=sum(not r["gate"] for r in T.values()), regret={}, diff={}, sigma={})
    def reg(x, arm, cp, bi):
        q = a[(x["v"], x["rep"])]; K = str(q["Ks"][bi]); lo = q["oracle"]["scores"][K]["mean"]; key = (x["v"], x["rep"])
        L = (T[key + (cp,)]["scores"][K] if arm == "thompson" else q["cp"][cp]["hub-first"]["MAP-pooled"]["scores"][K]["mean"] if arm == "M3-hub"
             else m[key]["cp"][cp][arm]["scores"][K])
        return (L - lo) / (q["empty"]["mean"] - lo)
    for cp in sorted({k[2] for k in T}):
        B = [dict(v=v, rep=r) for v, r in sorted(a) if (v, r, cp) in T]
        S = lambda f: dict(mean=float(np.mean([f(x) for x in B])), se=float(vboot(B, f)), n=len(B))
        out[f"rel_deg_added_{cp}"] = float(np.mean([r["rel_deg_added"] for r in T.values() if r["cp"] == cp]))
        for bi, b in enumerate((5, 10, 15)):
            for arm in ("random", "hub-first", "thompson", "M3-hub"):
                out["regret"][f"{cp}|b{b}|{arm}"] = S(lambda x: reg(x, arm, cp, bi))
                if arm != "thompson":
                    out["diff"][f"{cp}|b{b}|{arm}-thompson"] = S(lambda x: reg(x, arm, cp, bi) - reg(x, "thompson", cp, bi))
    for rep in (0, 1):
        for k in range(1, 7):
            p = fp(k, rep).replace(".npz", ".json")
            if os.path.exists(p):
                h = json.load(open(os.path.join(MA.OUT, f"fit_hub-first_r{k}_rep{rep}.json"))); t = json.load(open(p))
                out["sigma"][f"rep{rep}|r{k}"] = dict(thompson=t["sigma_th"]["median"], hub=h["sigma_th"]["median"], div=t["nuts"]["divergences"], ok=t["diag"]["pass"])
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "gate": gate()
    elif c == "chain": chain(int(sys.argv[2]))
    elif c == "jobs":
        labs = sys.argv[3:] or ["20"]; pp = os.path.join(OUT, "jobs.jsonl")
        done = {(r["v"], r["rep"], r["cp"]) for r in map(json.loads, open(pp))} if os.path.exists(pp) else set()
        J = [(v, r, l) for l in labs for r in (0, 1) for v in sorted(all_villages(), key=lambda v: -len(village(v)[0])) if (v, r, l) not in done]
        with get_context("fork").Pool(int(sys.argv[2])) as P:
            for r in P.imap_unordered(job, J):
                with open(pp, "a") as fh: fh.write(json.dumps(r) + "\n")
    else: summary()
