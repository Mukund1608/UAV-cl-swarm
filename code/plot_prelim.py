"""Plots + summary metrics for the preliminary run.
Reads results_prelim.json (heuristic, scratch, fine-tune, continual with strong reg. lambda=50, beta=2)
and results_continual_l5_b0.5.json (continual with weaker reg. lambda=5, beta=0.5)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.load(open("results_prelim.json"))
T = json.load(open("results_continual_l5_b0.5.json"))
# merge the tuned continual run in as its own method
R["curves"]["cl_tuned"] = T["curve"]
R["matrix"]["cl_tuned"] = T["matrix"]
R["detections"]["cl_tuned"] = T["detections"]
R["cl_tuned_commdrop"] = T["commdrop"]
R["curves"]["cl_strong"] = R["curves"].pop("continual")
R["matrix"]["cl_strong"] = R["matrix"].pop("continual")
R["cl_strong_commdrop"] = R.pop("continual_commdrop")

IT = R["iters"]
COL = {"cl_tuned": "#2a78d6", "finetune": "#eb6834", "scratch": "#1baf7a",
       "cl_strong": "#e87ba4", "heuristic": "#8a8a85"}
NAME = {"cl_tuned": "Continual MAPPO (λ=5, β=0.5)", "cl_strong": "Continual MAPPO, strong reg. (λ=50, β=2)",
        "finetune": "Naive fine-tuning", "scratch": "Retrain from scratch", "heuristic": "Static / reactive"}
INK, MUTED, GRID, SURF = "#1f1f1e", "#6b6a65", "#e6e5e0", "#fcfcfb"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "figure.facecolor": SURF, "axes.facecolor": SURF})


def smooth(y, k=5):
    y = np.asarray(y, float)
    return np.array([y[max(0, i - k + 1):i + 1].mean() for i in range(len(y))])


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


bounds = np.cumsum([0, IT["A"], IT["B"], IT["C"]])

# ---------------- Figure 1: adaptation trajectory across condition changes
fig, ax = plt.subplots(figsize=(10, 5.4))
labels = ["A: nominal", "B: jamming", "C: relay failure"]
for k in range(3):
    if k:
        ax.axvline(bounds[k], color=MUTED, lw=1, ls=":")
    ax.text((bounds[k] + bounds[k + 1]) / 2, 1.03, labels[k], ha="center", color=MUTED, fontsize=10)
    h = R["heuristic"]["ABC"[k]]["pdr"]
    ax.plot([bounds[k], bounds[k + 1]], [h, h], color=COL["heuristic"], lw=2, ls="--",
            label=NAME["heuristic"] if k == 0 else None)
for m, ls in [("scratch", "-"), ("finetune", "-"), ("cl_strong", (0, (4, 2))), ("cl_tuned", "-")]:
    c = R["curves"][m]
    for k in range(3):
        if k == 0 and m in ("scratch", "finetune"):
            continue   # these branch from the cl_strong run's phase-A weights
        sel = [p for p in c if bounds[k] <= p["it"] < bounds[k + 1]]
        ax.plot([p["it"] for p in sel], smooth([p["pdr"] for p in sel]), color=COL[m], lw=2, ls=ls,
                label=NAME[m] if k == 1 else None)
ax.set_xlim(0, bounds[-1]); ax.set_ylim(0, 1.08)
ax.set_xlabel("Training iteration (8 episodes each)")
ax.set_ylabel("On-time delivery ratio (training)")
style(ax)
ax.legend(loc="upper center", frameon=False, fontsize=9, ncol=3, bbox_to_anchor=(0.5, -0.16))
ax.set_title("Adaptation trajectory across condition changes (preliminary, 1 seed)", loc="left", color=INK, fontsize=12)
fig.tight_layout(); fig.savefig("fig_adaptation.png", dpi=200); plt.close(fig)

# ---------------- Figure 2: final policy on every condition (retention + unseen D)
methods = ["heuristic", "scratch", "finetune", "cl_strong", "cl_tuned"]
conds = ["A", "B", "C", "D"]
final = {m: (R["heuristic"] if m == "heuristic" else R["matrix"][m]["C"]) for m in methods}
fig, ax = plt.subplots(figsize=(10.5, 4.8))
w = 0.16
for j, m in enumerate(methods):
    xs = np.arange(4) + (j - 2) * w
    vals = [final[m][c]["pdr"] for c in conds]
    ax.bar(xs, vals, w - 0.02, color=COL[m], label=NAME[m])
    for xv, v in zip(xs, vals):
        ax.text(xv, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5, color=INK)
ax.set_xticks(range(4))
ax.set_xticklabels(["A: nominal\n(old)", "B: jamming\n(old)", "C: relay failure\n(current)", "D: mobile jammer\n+ failure (UNSEEN)"])
ax.set_ylim(0, 1.12); ax.set_ylabel("On-time delivery ratio (eval)")
style(ax)
ax.legend(loc="upper center", frameon=False, fontsize=9, ncol=3, bbox_to_anchor=(0.5, -0.2))
ax.set_title("Final policy (after A→B→C) tested on all conditions", loc="left", color=INK, fontsize=12)
fig.tight_layout(); fig.savefig("fig_retention.png", dpi=200); plt.close(fig)


# ---------------- summary metrics
def rec_time(curve, start, end, frac=0.9):
    y = smooth([p["pdr"] for p in curve if start <= p["it"] < end])
    target = frac * y[-5:].mean()
    hit = np.where(y >= target)[0]
    return int(hit[0]) if len(hit) else None


rows = []
for m in ["scratch", "finetune", "cl_strong", "cl_tuned"]:
    M = R["matrix"][m]
    F = [max(M[l][j]["pdr"] for l in ["A", "B", "C"]) - M["C"][j]["pdr"] for j in ["A", "B"]]
    bwt = np.mean([M["C"][j]["pdr"] - M[j][j]["pdr"] for j in ["A", "B"]])
    rt = [rec_time(R["curves"][m], bounds[k], bounds[k + 1]) for k in (1, 2)]
    fC = M["C"]["C"]
    rows.append(dict(method=NAME[m], forgetting=float(np.mean(F)), bwt=float(bwt), rec_B=rt[0], rec_C=rt[1],
                     pdr_C=fC["pdr"], pdr_D=M["C"]["D"]["pdr"], delay_C=fC["delay"], energy_C=fC["energy_per_pkt"],
                     commdrop_C=R[f"{m}_commdrop"]["pdr"] if f"{m}_commdrop" in R else None))
h = R["heuristic"]
rows.append(dict(method=NAME["heuristic"], forgetting=0.0, bwt=0.0, rec_B=None, rec_C=None,
                 pdr_C=h["C"]["pdr"], pdr_D=h["D"]["pdr"], delay_C=h["C"]["delay"], energy_C=h["C"]["energy_per_pkt"],
                 commdrop_C=R["heuristic_commdrop"]["pdr"]))
json.dump(rows, open("summary_prelim.json", "w"), indent=1, default=float)
print(f"{'method':42s} {'forget':>7s} {'BWT':>7s} {'recB':>5s} {'recC':>5s} {'PDR_C':>6s} {'PDR_D':>6s} {'delay':>6s} {'E/pkt':>6s} {'commC':>6s}")
for r in rows:
    cd = "-" if r["commdrop_C"] is None else f"{r['commdrop_C']:.3f}"
    print(f"{r['method']:42s} {r['forgetting']:7.3f} {r['bwt']:7.3f} {str(r['rec_B']):>5s} {str(r['rec_C']):>5s} "
          f"{r['pdr_C']:6.3f} {r['pdr_D']:6.3f} {r['delay_C']:6.2f} {r['energy_C']:6.2f} {cd:>6s}")
print("change detections:", {m: R["detections"][m] for m in R["detections"]}, " true changes at", [int(b) for b in bounds[1:3]])
