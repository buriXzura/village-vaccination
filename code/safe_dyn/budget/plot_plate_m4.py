"""Plate diagram of the full village tie model (M4), for the poster.

Usage: python code/safe_dyn/budget/plot_plate_m4.py
Writes ideas/figures/village-m4-plate.{png,pdf}.

log lambda_ij = alpha_v + beta'(z_i + z_j) + theta_i + theta_j + B^(v)_{c_i c_j};  A_ij ~ Bern(1 - exp(-lambda_ij))
alpha_v ~ N(mu, 1);  B^(v) ~ N(B, tau_B^2);  theta_i ~ N(0, sigma_theta^2)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Wedge

OUT = Path(__file__).resolve().parents[3] / "ideas/figures"
INK, INK2, EDGE = "#2c2c2a", "#5f5e5a", "#444441"
OBS_F, OBS_E, HALF = "#e1f5ee", "#0f6e56", "#9fe1cb"
R = 32

fig, ax = plt.subplots(figsize=(6.4, 5.04))
ax.set_xlim(0, 800)
ax.set_ylim(630, 0)
ax.set_aspect("equal")
ax.axis("off")


def plate(x, y, w, h, label, where="br"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=12",
                                fill=False, ec="#888780", lw=0.9))
    if where == "br":
        ax.text(x + w - 12, y + h - 10, label, ha="right", va="bottom", fontsize=14, color=INK2)
    elif where == "bl":
        ax.text(x + 12, y + h - 10, label, ha="left", va="bottom", fontsize=14, color=INK2)
    else:
        ax.text(x + 12, y + 8, label, ha="left", va="top", fontsize=14, color=INK2)


def node(x, y, text, kind="latent", r=R):
    fc, ec = ("white", EDGE) if kind != "observed" else (OBS_F, OBS_E)
    ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=1.1, zorder=3))
    if kind == "half":
        ax.add_patch(Wedge((x, y), r, -90, 90, fc=HALF, alpha=0.55, lw=0, zorder=4))
    ax.text(x, y, text, ha="center", va="center", fontsize=18, color=INK, zorder=5)
    return (x, y, r)


def arrow(a, b, label=None):
    import numpy as np
    (x1, y1, r1), (x2, y2, r2) = a, b
    d = np.hypot(x2 - x1, y2 - y1)
    ux, uy = (x2 - x1) / d, (y2 - y1) / d
    ax.annotate("", xy=(x2 - ux * (r2 + 3), y2 - uy * (r2 + 3)), xytext=(x1 + ux * (r1 + 2), y1 + uy * (r1 + 2)),
                arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=1.2, mutation_scale=15), zorder=2)
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 12, label, ha="center", va="top", fontsize=14, color=INK2)


# plates
plate(150, 80, 610, 480, "villages v = 1…68")
plate(400, 95, 345, 160, "households i", where="tl")
plate(196, 320, 549, 195, "pairs i < j", where="bl")

# nodes
sig = node(660, 36, r"$\sigma_\theta$")
mu = node(65, 160, r"$\mu$")
Bg = node(65, 262, r"$B$")
tau = node(65, 360, r"$\tau_B$")
beta = node(65, 460, r"$\beta$")
alpha = node(240, 160, r"$\alpha_v$")
Bv = node(240, 262, r"$B^{(v)}$", r=40)
z = node(500, 195, r"$z_i,c_i$", kind="observed", r=42)
th = node(660, 195, r"$\theta_i$")
A = node(355, 410, r"$A_{ij}$", kind="half", r=36)
O = node(600, 410, r"$O_{ij}$", kind="observed", r=36)

for a, b in ((sig, th), (mu, alpha), (Bg, Bv), (tau, Bv), (beta, A), (alpha, A), (Bv, A), (z, A), (th, A)):
    arrow(a, b)
arrow(O, A, "reveals")

# legend
for x, kind, lab in ((110, "latent", "Latent"), (290, "observed", "Observed"), (500, "half", "Seen if O = 1")):
    node(x, 600, "", kind=kind, r=11)
    ax.text(x + 18, 600, lab, ha="left", va="center", fontsize=14, color=INK2)

fig.patch.set_facecolor("white")
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"village-m4-plate.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
print("written", OUT / "village-m4-plate.pdf")
