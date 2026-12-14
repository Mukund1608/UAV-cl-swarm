"""Ablation plot (task 5): full continual method vs. no-EWC vs. no-replay.
results_ablations.json is 1 seed (time-constrained); results_main.json's
"continual" is averaged over 3 seeds -- plotted side by side regardless, with
seed counts labeled on the bars rather than hidden."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), "..")
RESULTS = os.path.join(ROOT, "documents", "figures")
M = json.load(open(os.path.join(RESULTS, "results_main.json")))
A = json.load(open(os.path.join(RESULTS, "results_ablations.json")))

INK, MUTED, GRID, SURF = "#1f1f1e", "#6b6a65", "#e6e5e0", "#fcfcfb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "figure.facecolor": SURF, "axes.facecolor": SURF})


def forgetting(matrix):
    F = [max(matrix[k][c]["pdr"] for k in matrix) - matrix["C"][c]["pdr"] for c in ("A", "B")]
    return float(np.mean(F))


seeds_main = list(M["per_seed"].keys())
full_vals = [forgetting(M["per_seed"][s]["matrix"]["continual"]) for s in seeds_main]
full_mean, full_std, full_n = np.mean(full_vals), np.std(full_vals), len(full_vals)

seeds_abl = list(A["per_seed"].keys())
no_ewc = [forgetting(A["per_seed"][s]["no_ewc"]) for s in seeds_abl]
no_replay = [forgetting(A["per_seed"][s]["no_replay"]) for s in seeds_abl]

bars = [("Full method\n(EWC + replay)", full_mean, full_std, full_n, "#2a78d6"),
        ("No EWC\n(replay only)", np.mean(no_ewc), np.std(no_ewc), len(no_ewc), "#5fb9e8"),
        ("No replay\n(EWC only)", np.mean(no_replay), np.std(no_replay), len(no_replay), "#f0a35f")]

fig, ax = plt.subplots(figsize=(7.5, 4.8))
xs = np.arange(3)
ax.bar(xs, [b[1] for b in bars], 0.55, yerr=[b[2] for b in bars], capsize=4, color=[b[4] for b in bars])
for x, b in zip(xs, bars):
    ax.text(x, b[1] + 0.01, f"{b[1]:.2f}\n(n={b[3]})", ha="center", fontsize=8.5, color=INK)
ax.set_xticks(xs); ax.set_xticklabels([b[0] for b in bars])
ax.axhline(0, color=MUTED, lw=1)
ax.set_ylabel("Forgetting F (mean over A, B): best-ever PDR − final PDR")
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_title("Ablation: which component prevents forgetting?\n(full: 3 seeds; ablations: 1 seed)",
             loc="left", color=INK, fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "fig_ablation.png"), dpi=200)
print("full:", full_mean, "no_ewc:", np.mean(no_ewc), "no_replay:", np.mean(no_replay))
print("Saved fig_ablation.png")
