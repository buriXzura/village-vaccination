"""Poster figure: one real village, what a 10% survey sees, and the two 10%-budget plans.

Usage: /opt/homebrew/Caskroom/miniconda/base/envs/networks/bin/python -I code/safe_dyn/budget/plot_village_picture.py
Plans, interviewee sets and regrets are loaded from results/survey_share/jobs.jsonl (rep 0, survey share 10%,
budget 10%); no refit.  Plans: "observed" (greedy on observed ties) and the full model M4-NUTS (greedy over 100
posterior-predictive networks; stored in results/m4_fill/jobs.jsonl).
Writes ideas/figures/village-picture.{png,pdf}.
"""
import json
import sys
from pathlib import Path

import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / ".." / "villages"))
from summ_ss import reg  # noqa: E402
from vmodel import village  # noqa: E402

V, REP, SHARE, BI = 57, 0, "10", 1
BLUE, ORANGE, INK = "#257de0", "#f47230", "#1f1f1f"

row = next(r for r in map(json.loads, open(HERE / "results/survey_share/jobs.jsonl")) if r["v"] == V and r["rep"] == REP)
K = row["Ks"][BI]
seen = np.array(row["seen"][SHARE])
plan_obs = row["arms"][SHARE]["observed"]["order"][:K]
# Posterior plan: the full model (M4-NUTS, results/m4_fill, same survey and job); regret against survey-share's oracle.
from summ_ss import L  # noqa: E402
m4 = next(r for r in map(json.loads, open(HERE / "results/m4_fill/jobs.jsonl"))
          if r["v"] == V and r["rep"] == REP and abs(r["share"] - int(SHARE) / 100) < 1e-9 and r["arm"] == "M4-NUTS")
assert m4["fd"]["Ks"][BI] == K and abs(m4["fd"]["empty"] - row["empty"]["mean"]) < 1e-6
plan_post = m4["fd"]["order"][:K]
lo = L(row, "oracle", SHARE, BI)
reg_obs = reg(row, "observed", SHARE, BI)
reg_post = (m4["fd"]["scores"][str(K)] - lo) / (row["empty"]["mean"] - lo)

A, _ = village(V)
n = len(A)
G = nx.from_numpy_array(A)
deg = A.sum(1)
pos = nx.spring_layout(G, seed=7, k=1.6 / np.sqrt(n), iterations=300)
is_seen = np.zeros(n, bool)
is_seen[seen] = True
obs_edges = [(i, j) for i, j in G.edges() if is_seen[i] or is_seen[j]]
size = 22 + 9 * deg

plt.rcParams.update({"font.size": 19})
fig, axs = plt.subplots(1, 3, figsize=(13, 4.6))
GREYN, GREYE = "#d6d6d6", "#cfcfcf"


def base(ax, edges, ecol, ew, ealpha):
    nx.draw_networkx_edges(G, pos, edgelist=edges, ax=ax, edge_color=ecol, width=ew, alpha=ealpha)


# (a) survey
ax = axs[0]
base(ax, obs_edges, "#2b2b2b", 0.9, 0.85)
rest = [i for i in range(n) if not is_seen[i]]
nx.draw_networkx_nodes(G, pos, nodelist=rest, node_size=size[rest], node_color=GREYN, linewidths=0, ax=ax)
nx.draw_networkx_nodes(G, pos, nodelist=list(seen), node_size=size[seen] * 1.3, node_color="#4a4a4a",
                       edgecolors=INK, linewidths=1.2, ax=ax)
ax.set_title("What the survey saw", fontsize=22, pad=6)
ax.text(0.5, -0.02, f"{len(seen)} of {n} households interviewed,\n{len(obs_edges)} of {G.number_of_edges()} ties seen",
        transform=ax.transAxes, ha="center", va="top", fontsize=19, color=INK)

# (b), (c) plans
for ax, plan, col, title, rg in ((axs[1], plan_obs, ORANGE, "Plan on observed ties", reg_obs),
                                 (axs[2], plan_post, BLUE, "Plan over full-model posterior", reg_post)):
    base(ax, list(G.edges()), "#c4c4c4", 0.6, 0.7)
    p = np.zeros(n, bool)
    p[plan] = True
    other = [i for i in range(n) if not p[i]]
    nx.draw_networkx_nodes(G, pos, nodelist=other, node_size=size[other], node_color=GREYN, linewidths=0, ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=list(plan), node_size=size[plan] * 2.2 + 60, node_color=col,
                           edgecolors="white", linewidths=1.0, ax=ax)
    ax.set_title(title, fontsize=22, pad=6)
    ax.text(0.5, -0.02, f"{K} households vaccinated\nregret {rg:.2f}", transform=ax.transAxes, ha="center", va="top",
            fontsize=19, color=col, fontweight="bold")

xs, ys = np.array(list(pos.values())).T
for ax in axs:
    ax.set_xlim(xs.min() - 0.08, xs.max() + 0.08)
    ax.set_ylim(ys.min() - 0.08, ys.max() + 0.08)
    ax.set_aspect("equal")
    ax.axis("off")
fig.patch.set_facecolor("white")
fig.tight_layout(w_pad=1.0)
out = ROOT / "ideas/figures"
for ext in ("png", "pdf"):
    fig.savefig(out / f"village-picture.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
print(V, n, K, len(seen), len(obs_edges), G.number_of_edges(), reg_obs, reg_post, len(set(plan_obs) & set(plan_post)))
