"""Mobility-vs-communication tradeoff plot (task 5 requirement), from the
supplementary 1-seed measurement in documents/figures/results_mobility.json."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), "..")
R = json.load(open(os.path.join(ROOT, "documents", "figures", "results_mobility.json")))

COL = {"heuristic": "#8a8a85", "finetune": "#eb6834", "continual": "#2a78d6"}
NAME = {"heuristic": "Static / reactive", "finetune": "Naive fine-tuning", "continual": "Continual MAPPO (ours)"}
INK, MUTED, GRID, SURF = "#1f1f1e", "#6b6a65", "#e6e5e0", "#fcfcfb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "figure.facecolor": SURF, "axes.facecolor": SURF})

methods = ["heuristic", "finetune", "continual"]
fig, ax = plt.subplots(figsize=(8, 4.8))
w = 0.32
for j, m in enumerate(methods):
    pre, rec = R[m]["kappa_pre"], R[m]["kappa_recovery"]
    ax.bar(j - w / 2, pre, w, color=COL[m], alpha=0.55, label="steady-state (B)" if j == 0 else None)
    ax.bar(j + w / 2, rec, w, color=COL[m], label="during recovery (B→C)" if j == 0 else None)
    ax.text(j - w / 2, pre + 0.02, f"{pre:.2f}", ha="center", fontsize=8.5, color=INK)
    ax.text(j + w / 2, rec + 0.02, f"{rec:.2f}", ha="center", fontsize=8.5, color=INK)
ax.set_xticks(range(3)); ax.set_xticklabels([NAME[m] for m in methods])
ax.set_ylim(0, 1.0)
ax.set_ylabel("Mobility share κ_mob (non-hover moves / all decisions)")
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="upper left", frameon=False, fontsize=9)
ax.set_title("Mobility vs. communication: how each method resolves disruption\n(1 seed, supplementary)",
             loc="left", color=INK, fontsize=11.5)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "documents", "figures", "fig_mobility.png"), dpi=200)
print("Saved fig_mobility.png")
print({m: {"kappa_pre": R[m]["kappa_pre"], "kappa_recovery": R[m]["kappa_recovery"]} for m in methods})
