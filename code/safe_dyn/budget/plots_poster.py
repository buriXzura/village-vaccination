"""Poster figures for the village immunisation results, read from saved summaries.

Usage: python code/safe_dyn/budget/plots_poster.py  (makes the four charts used in the report)
Writes PNG and PDF to ideas/figures/.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "code/safe_dyn/budget/results"
OUT = ROOT / "ideas/figures"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, INK, INK2 = "#8a8a8a", "#1f1f1f", "#5c5c5c"
LBLUE, LAQUA, LGREY = "#9cc3f0", "#86dcc6", "#c4c4c4"
# colour = model everywhere: blue full model, aqua simpler model, orange observed ties,
# dark ink knows-the-network; light shade = point estimate, solid = full posterior.

plt.rcParams.update({
    "font.size": 18, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
    "grid.linewidth": 0.8, "lines.linewidth": 2, "legend.frameon": False,
})


def load(name):
    return json.load(open(RES / name / "summary.json"))


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def line(ax, xs, cells, color, label, marker="o"):
    m = [c["mean"] for c in cells]
    se = [c["se"] for c in cells]
    ax.errorbar(xs, m, yerr=[1.96 * s for s in se], color=color, marker=marker,
                ms=8, mec="white", mew=1.5, capsize=0, elinewidth=1.2, label=label)
    return m


def hline(ax, y, text):
    ax.axhline(y, color=GREY, lw=1.2, ls=(0, (4, 3)), zorder=0)
    ax.text(1.0, y, f" {text}", transform=ax.get_yaxis_transform(), va="center",
            ha="left", color=INK2, fontsize=16)


# 1. Household network: regret against survey share, 10% dose budget.
def fig_survey_share():
    r = load("survey_share")["regret"]
    S = [0, 5, 10, 20, 40]
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    f = load("m4_fill")["regret"]
    line(ax, [5, 10, 20], [f[f"s{s}|b10|M4-NUTS"] for s in (5, 10, 20)], BLUE, "Full model")
    line(ax, S, [r[f"b10|s{s}|NUTS-pooled"] for s in S], AQUA, "Simpler model", marker="s")
    line(ax, S[1:], [r[f"b10|s{s}|observed"] for s in S[1:]], ORANGE,
         "Observed ties only", marker="D")
    hline(ax, r["b10|s0|random"]["mean"], "random")
    hline(ax, r["b10|s0|acq-ask"]["mean"], "acquaintance")
    ax.set_xticks(S)
    ax.set_xticklabels([f"{s}%" for s in S])
    ax.set_xlabel("Share of households surveyed")
    ax.set_ylabel("Regret (0 = knows the network)")
    ax.set_ylim(0, 0.52)
    ax.set_title("Household network, doses for 10% of households", loc="left",
                 fontsize=19, color=INK)
    h, l = ax.get_legend_handles_labels()
    ax.legend([x[0] for x in h], l, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3,
              fontsize=16, handlelength=1.6, columnspacing=1.0)
    save(fig, "village-survey-share")


# 2. Ablation as a build-up (MAP point estimates of the simpler model, 10% doses),
#    plus the full model (NUTS, results/m4_fill) on the 10% survey.
def fig_ablation():
    A = load("ablation")["A"]
    f = load("m4_fill")["regret"]
    arms = [("observed", "Observed ties only"), ("density-only", "Density only"),
            ("no-caste", "+ household features"), ("full", "+ caste mixing = simpler"),
            ("M4", "+ sociability = full model")]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharex=True)
    for ax, s, title in zip(axes, (0, 10), ("No survey", "10% survey")):
        rows = []
        for k, lab in arms:
            c = f.get(f"s{s}|b10|M4-NUTS") if k == "M4" else A.get(f"b10|{s}|{k}")
            rows.append((lab, c))
        y = range(len(rows))
        cols = {"Observed ties only": ORANGE, "+ caste mixing = simpler": AQUA,
                "+ sociability = full model": BLUE}
        cols = [cols.get(lab, LGREY) for lab, _ in rows]
        ax.barh([i for i, (_, c) in enumerate(rows) if c], [c["mean"] for _, c in rows if c],
                xerr=[1.96 * c["se"] for _, c in rows if c],
                color=[cl for cl, (_, c) in zip(cols, rows) if c], height=0.6,
                error_kw=dict(ecolor=INK2, elinewidth=1))
        for i, (_, c) in enumerate(rows):
            if c:
                ax.text(c["mean"] + 1.96 * c["se"] + 0.012, i, f"{c['mean']:.2f}", va="center",
                        fontsize=17, color=INK)
            else:
                ax.text(0.012, i, "n/a", va="center", fontsize=16, color=INK2)
        ax.set_yticks(list(y))
        ax.set_yticklabels([lab for lab, _ in rows])
        ax.set_ylim(len(rows) - 0.5, -0.75)
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=19, color=INK)
        ax.set_xlabel("Regret")
        ax.set_xlim(0, 0.56)
    axes[1].tick_params(labelleft=False)
    fig.tight_layout()
    save(fig, "village-ablation")


# 2b. Posterior predictive check on the 20% surveys (ideas/hyper-results-2026-12-15.md,
#     mean of reps 0 and 1).
def fig_ppc():
    stats = [("Spread of ties (SD)", 4.18, 3.34, 4.30), ("Triangles per village", 48.8, 22.4, 28.8)]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.9))
    labs = ["Survey data", "Simpler model", "Full model"]
    cols = ["#4a4a4a", AQUA, BLUE]
    for ax, (name, *v) in zip(axes, stats):
        ax.bar(range(3), v, color=cols, width=0.62)
        for i, x in enumerate(v):
            ax.text(i, x * 1.02, f"{x:.1f}" if x < 10 else f"{x:.0f}", ha="center", va="bottom",
                    fontsize=17, color=INK)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["Data", "Simpler", "Full"])
        ax.set_ylim(0, max(v) * 1.22)
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)
        ax.set_title(name, loc="left", fontsize=19, color=INK)
    fig.tight_layout()
    save(fig, "village-ppc")


# 3. Person network: pooled vs alone vs observed, 10% budget.
def fig_person():
    r = load("person_pool")["regret"]
    S = [0, 5, 10, 20]
    pooled = [r["cold_s0@0.1"]] + [r[f"pooled_s{s}@0.1"] for s in S[1:]]
    fig, ax = plt.subplots(figsize=(6.2, 4))
    line(ax, S, pooled, BLUE, "Pooled model")
    line(ax, S[1:], [r[f"alone_s{s}@0.1"] for s in S[1:]], AQUA,
         "Each village fitted alone", marker="s")
    line(ax, S, [r[f"observed_s{s}@0.1"] for s in S], ORANGE,
         "Observed ties only", marker="D")
    hline(ax, r["random@0.1"]["mean"], "random")
    hline(ax, r["degree-oracle@0.1"]["mean"], "true-degree ranking")
    ax.set_xticks(S)
    ax.set_xticklabels([f"{s}%" for s in S])
    ax.set_xlabel("Share of people surveyed")
    ax.set_ylabel("Regret (0 = knows the network)")
    ax.set_ylim(0, 0.52)
    ax.set_title("Person network, doses for 10% of people", loc="left",
                 fontsize=19, color=INK)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.07))
    save(fig, "village-person-network")


# 4. Adaptive survey: hub-first vs random interviews, both models, two budgets.
def fig_adaptive():
    r = load("adaptive")["regret"]
    q = load("m4_adaptive")["regret"]
    S = [10, 15, 20]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
    for ax, b in zip(axes, (5, 10)):
        for rule, ls, mk, tag in (("hub-first", "-", "o", "hubs first"), ("random", (0, (4, 2.5)), "s", "random")):
            for cells, col, name in (([q[f"b{b}|{s}|{rule}|M4"] for s in S], BLUE, "Full model"),
                                     ([r[f"b{b}|{s}|{rule}|MAP-pooled"] for s in S], AQUA, "Simpler model")):
                eb = ax.errorbar(S, [c["mean"] for c in cells], yerr=[1.96 * c["se"] for c in cells],
                                 color=col, marker=mk, ls=ls, ms=9, mec="white", mew=1.5, capsize=0,
                                 elinewidth=1.4, label=f"{name}, {tag}")
                eb[2][0].set_linestyle("-")
        ax.set_xticks(S)
        ax.set_xticklabels([f"{s}%" for s in S])
        ax.set_xlabel("Share of households surveyed")
        ax.set_title(f"Doses for {b}% of households", loc="left", fontsize=19, color=INK)
    axes[0].set_ylabel("Regret")
    axes[0].set_ylim(0, 0.3)
    h, l = axes[0].get_legend_handles_labels()
    h = [x[0] for x in h]
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.17), fontsize=17, handlelength=3)
    fig.tight_layout()
    save(fig, "village-adaptive")


# 5. Safety target (68 villages, f = 0.2, R = 1.0 and 1.2 pooled; numbers from
#    ideas/village-results-2026-11-28.md, results/run3/summary.json).
def fig_safety():
    # M3 / M4 on random 20% surveys (safety-m3 + m4 + m4-fill results, 2026-12-15)
    rows = [("Observed ties only", 0.875, 0.024, ORANGE),
            ("Simpler model, point estimate", 0.327, 0.034, LAQUA),
            ("Simpler model, full posterior", 0.316, 0.033, AQUA),
            ("Full model, posterior means", 0.397, 0.033, LBLUE),
            ("Full model, full posterior", 0.206, 0.033, BLUE),
            ("Knows the network", 0.040, 0.013, INK)]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    y = list(range(len(rows)))
    ax.barh(y, [r[1] for r in rows], xerr=[1.96 * r[2] for r in rows],
            color=[r[3] for r in rows], height=0.62,
            error_kw=dict(ecolor=INK2, elinewidth=1))
    for i, r in enumerate(rows):
        ax.text(r[1] + 1.96 * r[2] + 0.015, i, f"{r[1]:.2f}", va="center",
                fontsize=17, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Share of plans unsafe on the true network")
    ax.set_title("Safety target, 20% survey: P(outbreak > 25%) \u2264 0.1", loc="left",
                 fontsize=19, color=INK)
    fig.tight_layout()
    save(fig, "village-safety")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fig_survey_share()
    fig_ablation()
    fig_adaptive()
    fig_ppc()
    print("written to", OUT)
