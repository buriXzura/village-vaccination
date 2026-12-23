"""Adaptive interviewing with M4-NUTS (ideas/spec-m4-adaptive-2026-12-15.md).
Copy of adaptive.py's random and hub-first rules, rounds and checkpoints, with M3's joint MAP replaced by a joint M4-NUTS fit
(m4.py full: non-centred, 4 chains x (1000 + 1000), target_accept 0.9) and planning through m4_fill.fd_path (= m4.job's
fixed-dose path: R = 1, 'mean' greedy, budgets 5/10/15%).

Hub-first score: m4_worlds' Ek = observed degree + mean over the M thinned NUTS draws of hidden expected degree
(the posterior mean of household i's expected degree), stable argsort, top un-interviewed households.

Fit reuse (gated per village before use): random seen sets at rounds 0 / 2 / 6 and hub-first's round 0 must equal
survey-share's 5% / 10% / 20% random surveys; if all 68 villages match, the m4_fill 5% and 10% fits and Run 3's 20% fit are
used, else a fresh fit is made. New NUTS seeds: 1000 + 100 rep + 10 k + ri (ri: random 0, hub-first 1).

python m4_adaptive.py chain <rule> <rep>        fits for one (rule, rep) chain, rounds in order -> results/m4_adaptive/
python m4_adaptive.py pilot [workers]           checkpoint jobs for <workers> villages, rep 0 (gates + seconds only)
python m4_adaptive.py jobs [workers]            checkpoint jobs, 68 villages x reps 0, 1 -> jobs.jsonl
python m4_adaptive.py summary"""
import os, sys, json, time
from multiprocessing import get_context
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m4  # noqa: E402  (sets XLA host device count before jax loads)
from m4 import data, run_nuts, diagnostics, m4_worlds  # noqa: E402
from m4_fill import fd_path, nuts_path, ssjob, OUT as FILL_OUT  # noqa: E402
from adaptive import TARGETS, CHECK, size, OUT as AD_OUT  # noqa: E402
from survey_share import SSurvey, OUT as SS_OUT  # noqa: E402
from run_budget import M  # noqa: E402
from vmodel import village  # noqa: E402
from run3 import all_villages  # noqa: E402

OUT = os.path.join(HERE, "results", "m4_adaptive")
RULES = ["random", "hub-first"]
REUSE = {0: 0.05, 2: 0.10, 6: 0.20}                    # round -> survey-share share whose random fit may be reused


def fresh_path(rule, k, rep):
    return os.path.join(OUT, f"fit_{rule}_r{k}_rep{rep}.npz")


def fit_path(rule, k, rep):
    """Fit used for (rule, round k, rep): a reused survey-share-equal fit if the gate passed, else this run's own fit."""
    g = json.load(open(os.path.join(OUT, f"gate_{rule}_rep{rep}.json")))
    if k in REUSE and g["reuse"][str(k)]:
        return nuts_path(REUSE[k], rep)
    return fresh_path(rule, k, rep)


def fit_nuts(svs, path, seed):
    """m4_fill.fit_nuts on given surveys (same code path; eps_B_mean / u_th_mean are not saved, n_seen and flags are added)."""
    vs = all_villages()
    d = data(svs, "full")
    s, info = run_nuts(d, "full", seed=seed)
    dg = diagnostics(s)
    flat = {k: v.reshape(-1, *v.shape[2:]) for k, v in s.items()}
    idx = np.linspace(0, len(flat["mu"]) - 1, M).astype(int)
    save = dict(villages=np.array(vs))
    for k, v in flat.items():
        if k in ("u_th", "eps_B"):
            continue
        save[k] = v[idx]
        save[k + "_all"] = v if v.ndim <= 2 and v.size <= 5e5 else v[idx]
    save["Bv_free"] = (flat["Bfree"][:, None, :] + flat["tau_B"][:, None, None] * flat["eps_B"])[idx]
    save["theta"] = (flat["sigma_th"][:, None] * flat["u_th"])[idx]
    save["off"] = d["off"]
    np.savez_compressed(path, **save)
    q = lambda x: dict(median=float(np.median(x)), q10=float(np.quantile(x, 0.1)), q90=float(np.quantile(x, 0.9)))
    flags = dict(divergent=info["divergences"] > 0, rhat_over_101=any(x["rhat_max"] > 1.01 for k, x in dg.items() if k != "pass"))
    js = dict(seed=seed, nuts=info, diag=dg, flags=flags, n_terms=int(len(d["Y"])), n_seen=int(sum(s_.seen.sum() for s_ in svs)),
              tau_B=q(flat["tau_B"]), sigma_th=q(flat["sigma_th"]))
    json.dump(js, open(path.replace(".npz", ".json"), "w"), indent=1)
    return {k: js[k] for k in ("seed", "nuts", "diag", "flags", "n_terms", "n_seen")}      # tau / sigma not printed


def done_fit(p, n_seen):
    """A finished fit for these seen sets: its json exists (written after the npz) and records the same total seen count."""
    q = p.replace(".npz", ".json")
    return os.path.exists(q) and json.load(open(q)).get("n_seen") == n_seen


# ---------------- one (rule, rep) chain ----------------
def chain(rule, rep):
    os.makedirs(OUT, exist_ok=True)
    ri = RULES.index(rule)
    vs = all_villages()
    n = {v: len(village(v)[0]) for v in vs}
    seen = {v: [int(i) for i in np.flatnonzero(SSurvey(v, rep, 0.05).seen)] for v in vs}
    added = {}
    gate = dict(rule=rule, rep=rep, reuse={}, mismatch={})

    def check(k):
        """Per-village gate: this chain's seen set at round k equals survey-share's random survey at REUSE[k]."""
        lab = str(int(round(100 * REUSE[k])))
        bad = [v for v in vs if sorted(seen[v]) != ssjob(v, rep)["seen"][lab]]
        ok = os.path.exists(nuts_path(REUSE[k], rep)) and os.path.exists(nuts_path(REUSE[k], rep).replace(".npz", ".json"))
        gate["reuse"][str(k)] = (not bad) and ok
        gate.setdefault("reuse_file_exists", {})[str(k)] = ok
        gate["mismatch"][str(k)] = bad

    check(0)
    if rule == "hub-first":
        for k in (2, 6):
            gate["reuse"][str(k)] = False                   # hub-first surveys are not random: always fit fresh
    log = dict(rule=rule, rep=rep, fits={}, sel_sec={}, fit_sec={})
    for k in range(1, len(TARGETS)):
        t = time.time()
        if rule == "hub-first":
            zp = (nuts_path(0.05, rep) if gate["reuse"]["0"] else fresh_path(rule, 0, rep)) if k == 1 else fresh_path(rule, k - 1, rep)
            if k == 1 and not gate["reuse"]["0"] and not done_fit(zp, sum(len(x) for x in seen.values())):
                log["fits"]["r0"] = fit_nuts([SSurvey(v, rep, None, seen=seen[v]) for v in vs], zp, 1000 + 100 * rep + ri)
            z = np.load(zp)
            z = {q: z[q] for q in ("alpha", "Bv_free", "beta", "theta", "off", "villages")}
            assert list(z["villages"]) == vs
        for j, v in enumerate(vs):
            b = size(TARGETS[k], n[v]) - len(seen[v])
            sset = set(seen[v])
            if rule == "random":
                perm = np.random.default_rng([v, rep, 2031]).permutation(n[v])
                new = [int(i) for i in perm[len(seen[v]):len(seen[v]) + b]]
            else:
                S = SSurvey(v, rep, None, seen=seen[v])
                _, Ek, _ = m4_worlds(S, z, j, "full", np.random.default_rng([v, rep, 14, ri, k]))
                new = [int(i) for i in np.argsort(-Ek, kind="stable") if i not in sset][:b]
            assert len(new) == b and len(set(new)) == b and not (set(new) & sset), (rule, v, k)
            added[f"{v}|{k}"] = new
            seen[v] = seen[v] + new
        log["sel_sec"][f"r{k}"] = time.time() - t
        if k in REUSE:
            check(k) if rule == "random" else None
        json.dump(gate, open(os.path.join(OUT, f"gate_{rule}_rep{rep}.json"), "w"), indent=1)
        need = rule == "hub-first" or k == 4 or (k in REUSE and not gate["reuse"][str(k)])
        p = fresh_path(rule, k, rep)
        if need and done_fit(p, sum(len(x) for x in seen.values())):
            need = False
            print(rule, rep, f"r{k}", "resumed from existing fit", flush=True)
        if need:
            t = time.time()
            log["fits"][f"r{k}"] = fit_nuts([SSurvey(v, rep, None, seen=seen[v]) for v in vs], p, 1000 + 100 * rep + 10 * k + ri)
            log["fit_sec"][f"r{k}"] = time.time() - t
            print(rule, rep, f"r{k}", json.dumps(log["fits"][f"r{k}"]), f"{log['fit_sec'][f'r{k}']:.0f}s", flush=True)
        elif not (rule == "hub-first" or k == 4):
            print(rule, rep, f"r{k}", "reused", flush=True)
        json.dump(dict(log, seen={str(v): seen[v] for v in vs}, added=added),
                  open(os.path.join(OUT, f"chain_{rule}_rep{rep}.json"), "w"))
    print("chain done", rule, rep, json.dumps(gate["reuse"]), flush=True)


# ---------------- checkpoint jobs ----------------
_Z, _CH, _REF = {}, {}, {}


def loadz(path):
    if path not in _Z:
        z = np.load(path)
        _Z[path] = {q: z[q] for q in ("alpha", "Bv_free", "beta", "theta", "off", "villages")}
    return _Z[path]


def refs(v, rep):
    """Earlier M4-NUTS fixed-dose orders on the same random surveys: m4_fill 10% and Run 3 20%."""
    if not _REF:
        for r in map(json.loads, open(os.path.join(FILL_OUT, "jobs.jsonl"))):
            if r["share"] == 0.10 and r["arm"] == "M4-NUTS":
                _REF[(r["v"], r["rep"], "10")] = r["fd"]["order"]
        for r in map(json.loads, open(os.path.join(m4.OUT, "jobs_full.jsonl"))):
            _REF[(r["v"], r["rep"], "20")] = r["fd"]["order"]
    return _REF


def job(args):
    v, rep = args[:2]
    pilot = len(args) > 2 and args[2]
    t0 = time.time()
    ss = ssjob(v, rep)
    res = dict(v=v, rep=rep, cp={}, gate={}, sec={})
    for rule in RULES:
        if (rule, rep) not in _CH:
            c = json.load(open(os.path.join(OUT, f"chain_{rule}_rep{rep}.json")))["seen"]
            assert all(len(c[str(u)]) == size(TARGETS[-1], len(village(u)[0])) for u in all_villages()), ("chain unfinished", rule, rep)
            _CH[(rule, rep)] = c
    for k, (lab, wt) in CHECK.items():
        for rule in RULES:
            full = _CH[(rule, rep)][str(v)]
            S0 = SSurvey(v, rep, 0.05)
            n = S0.n
            seen = full[:size(TARGETS[k], n)]
            assert len(seen) == size(TARGETS[k], n)
            S = SSurvey(v, rep, None, seen=seen)
            z = loadz(fit_path(rule, k, rep))
            j = list(z["villages"]).index(v)
            t = time.time()
            W, Ek, _ = m4_worlds(S, z, j, "full", np.random.default_rng([v, rep, 13, wt]))
            fd, _ = fd_path(S, W, Ek, v, rep)
            res["sec"][f"{lab}|{rule}"] = time.time() - t
            res["cp"].setdefault(lab, {})[rule] = dict(seen=seen, **fd)
            g = res["gate"]
            g["empty_equals_survey_share"] = g.get("empty_equals_survey_share", True) and abs(fd["empty"] - ss["empty"]["mean"]) < 1e-12
            g["start_is_ss5"] = g.get("start_is_ss5", True) and sorted(full[:int(S0.seen.sum())]) == [int(i) for i in np.flatnonzero(S0.seen)]
            if rule == "random" and lab in ("10", "20"):
                g[f"random{lab}_seen_equals_ss"] = sorted(seen) == ss["seen"][lab]
                g[f"random{lab}_order_reproduces_m4"] = fd["order"] == refs(v, rep)[(v, rep, lab)]
    res["t"] = time.time() - t0
    if pilot:
        res["cp"] = {}
    print(f"v{v} rep{rep} {res['t']:.0f}s " + (json.dumps(res["gate"]) if pilot else ""), flush=True)
    return res


# ---------------- summary ----------------
def summary():
    from summ_budget import vboot
    rows = {(r["v"], r["rep"]): r for r in map(json.loads, open(os.path.join(OUT, "jobs.jsonl")))}
    m3 = {(r["v"], r["rep"]): r for r in map(json.loads, open(os.path.join(AD_OUT, "jobs.jsonl")))}
    keys = sorted(m3)
    base = [dict(v=v, rep=rep) for v, rep in keys]
    out = dict(n_rows=len(rows), regret={}, diff={}, gate_failures={}, fits={}, overlap={})
    for r in rows.values():
        for g, ok in r["gate"].items():
            out["gate_failures"][g] = out["gate_failures"].get(g, 0) + int(not ok)

    def reg(x, model, rule, cp, bi):
        a = m3[(x["v"], x["rep"])]
        K = str(a["Ks"][bi]); lo = a["oracle"]["scores"][K]["mean"]; den = a["empty"]["mean"] - lo
        if den <= 0:
            return None
        L = a["cp"][cp][rule]["MAP-pooled"]["scores"][K]["mean"] if model == "M3" else rows[(x["v"], x["rep"])]["cp"][cp][rule]["scores"][K]
        return (L - lo) / den
    sub = lambda a, b: None if a is None or b is None else a - b
    mci = lambda f: (lambda vals: dict(mean=float(np.mean(vals)), se=vboot(base, f), n=len(vals)))([y for y in map(f, base) if y is not None])
    for bi, b in enumerate((5, 10, 15)):
        for cp in ("10", "15", "20"):
            for rule in RULES:
                for model in ("M4", "M3"):
                    out["regret"][f"b{b}|{cp}|{rule}|{model}"] = mci(lambda x, m=model, r=rule, c=cp, i=bi: reg(x, m, r, c, i))
                out["diff"][f"b{b}|{cp}|{rule}|M3-M4"] = mci(lambda x, r=rule, c=cp, i=bi: sub(reg(x, "M3", r, c, i), reg(x, "M4", r, c, i)))
            for model in ("M4", "M3"):
                out["diff"][f"b{b}|{cp}|{model}|random-hub"] = mci(lambda x, m=model, c=cp, i=bi: sub(reg(x, m, "random", c, i), reg(x, m, "hub-first", c, i)))
    adv = lambda x, m, cp, bi: sub(reg(x, m, "random", cp, bi), reg(x, m, "hub-first", cp, bi))
    gain = lambda x, rule, cp, bi: sub(reg(x, "M3", rule, cp, bi), reg(x, "M4", rule, cp, bi))
    V = {}
    d = out["diff"]["b10|20|hub-first|M3-M4"]; V["A1"] = dict(diff=d, holds=bool(d["mean"] > 2 * d["se"]))
    d = mci(lambda x: sub(adv(x, "M4", "20", 1), adv(x, "M3", "20", 1)))
    V["A2"] = dict(adv_M4=out["diff"]["b10|20|M4|random-hub"], adv_M3=out["diff"]["b10|20|M3|random-hub"], diff=d, holds=bool(d["mean"] >= 0))
    d = mci(lambda x: sub(gain(x, "hub-first", "10", 0), gain(x, "random", "10", 0)))
    V["A3"] = dict(gain_hub=out["diff"]["b5|10|hub-first|M3-M4"], gain_random=out["diff"]["b5|10|random|M3-M4"], diff=d, holds=bool(d["mean"] >= 0))
    # A4 (report only): interviewed-set overlap at 20%, M4 vs M3 hub-first; share of the b10 plan that was interviewed
    ov, ova, vi4, vi3 = [], [], [], []
    for (v, rep) in keys:
        s4 = rows[(v, rep)]["cp"]["20"]["hub-first"]["seen"]; s3 = m3[(v, rep)]["cp"]["20"]["hub-first"]["seen"]
        n5 = int(SSurvey(v, rep, 0.05).seen.sum())
        ov.append(len(set(s4) & set(s3)) / len(s4)); ova.append(len(set(s4[n5:]) & set(s3[n5:])) / max(1, len(s4) - n5))
        K = m3[(v, rep)]["Ks"][1]
        vi4.append(np.mean([i in set(s4) for i in rows[(v, rep)]["cp"]["20"]["hub-first"]["order"][:K]]))
        vi3.append(np.mean([i in set(s3) for i in m3[(v, rep)]["cp"]["20"]["hub-first"]["MAP-pooled"]["order"][:K]]))
    V["A4"] = dict(overlap_all=float(np.mean(ov)), overlap_added=float(np.mean(ova)), vacc_interviewed_M4=float(np.mean(vi4)),
                   vacc_interviewed_M3=float(np.mean(vi3)), note="report only")
    out["predictions"] = V
    out["verdicts"] = {k: ("SUPPORTED" if x["holds"] else "NOT SUPPORTED") for k, x in V.items() if "holds" in x}
    for rule in RULES:
        for rep in (0, 1):
            for k in range(0, len(TARGETS)):
                p = fresh_path(rule, k, rep).replace(".npz", ".json")
                if os.path.exists(p):
                    out["fits"][f"{rule}|r{k}|rep{rep}"] = json.load(open(p))
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print("\n".join(f"{k}: {x['mean']:.3f} ({x['se']:.3f}) n{x['n']}" for blk in ("regret", "diff") for k, x in out[blk].items() if x))
    print(json.dumps(V["A4"]), out["verdicts"], out["gate_failures"])
    if any(out["gate_failures"].values()):
        print("!!! GATE FAILURES:", {k: x for k, x in out["gate_failures"].items() if x}, flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    c = sys.argv[1]
    if c == "chain":
        chain(sys.argv[2], int(sys.argv[3]))
    elif c == "summary":
        summary()
    elif c in ("pilot", "jobs"):
        w = int(sys.argv[2]) if len(sys.argv) > 2 else 8
        vs = all_villages()
        pp = os.path.join(OUT, "pilot.jsonl" if c == "pilot" else "jobs.jsonl")
        done = {(r["v"], r["rep"]) for r in map(json.loads, open(pp))} if os.path.exists(pp) else set()
        if c == "pilot":
            by = sorted(vs, key=lambda v: len(village(v)[0]))
            jobs = [(by[int(i)], 0, True) for i in np.linspace(0, len(by) - 1, w).astype(int)]    # spread of sizes
        else:
            jobs = [(v, rep) for rep in (0, 1) for v in vs]
        jobs = sorted([x for x in jobs if (x[0], x[1]) not in done], key=lambda x: -len(village(x[0])[0]))
        with get_context("fork").Pool(w) as pool:
            for r in pool.imap_unordered(job, jobs):
                with open(pp, "a") as fh:
                    fh.write(json.dumps(r) + "\n")
        with open(os.path.join(OUT, f"{c}.log"), "a") as fh:
            fh.write("finished\n")
