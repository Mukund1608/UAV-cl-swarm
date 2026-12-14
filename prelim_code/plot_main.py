"""
Plots for task 6, built from results/results_main.json (task 4) and, if present,
results/results_ablations.json (task 5). Averages the 3 seeds with error bars
where there's seed variance (heuristic has none -- it isn't trained).
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), "..")
RESULTS = os.path.join(ROOT, "documents", "figures")
FIGS = os.path.join(ROOT, "documents", "figures")

R = json.load(open(os.path.join(RESULTS, "results_main.json")))
SEEDS = list(R["per_seed"].keys())
METHODS = ["heuristic", "scratch", "finetune", "continual"]
CONDS = ["A", "B", "C", "D"]
COL = {"heuristic": "#8a8a85", "scratch": "#1baf7a", "finetune": "#eb6834", "continual": "#2a78d6"}
NAME = {"heuristic": "Static / reactive", "scratch": "Retrain from scratch",
        "finetune": "Naive fine-tuning", "continual": "Continual MAPPO (ours)"}
INK, MUTED, GRID, SURF = "#1f1f1e", "#6b6a65", "#e6e5e0", "#fcfcfb"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "figure.facecolor": SURF, "axes.facecolor": SURF})


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def final_metric(method, cond, field):
    """Final-policy (after C) value of `field` on `cond`, per seed, alongside pdr so
    callers can tell zero-delivery runs apart (where delay/energy fall back to a
    1e-9 floor-division artifact, not a real measurement)."""
    if method == "heuristic":
        return [R["heuristic"][cond][field]], [R["heuristic"][cond]["pdr"]]
    vals = [R["per_seed"][s]["matrix"][method]["C"][cond][field] for s in SEEDS]
    pdrs = [R["per_seed"][s]["matrix"][method]["C"][cond]["pdr"] for s in SEEDS]
    return vals, pdrs


def grouped_bar(field, ylabel, title, fname, fmt="{:.2f}", mask_zero_delivery=False):
    """mask_zero_delivery: for fields like delay/energy that are undefined when
    nothing was delivered (max(delivered, 1e-9) in mappo.py turns 0 deliveries
    into a meaningless huge-or-zero number, not a real measurement) -- drop those
    seeds from the average and label the bar "N/A" if every seed had zero delivery."""
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    w = 0.19
    all_means = []
    for j, m in enumerate(METHODS):
        xs = np.arange(len(CONDS)) + (j - 1.5) * w
        means, stds, labels = [], [], []
        for c in CONDS:
            vals, pdrs = final_metric(m, c, field)
            if mask_zero_delivery:
                vals = [v for v, p in zip(vals, pdrs) if p > 0.01]
            if not vals:
                means.append(0.0); stds.append(0.0); labels.append("N/A\n(0 delivered)")
            else:
                mv = np.mean(vals)
                means.append(mv); stds.append(np.std(vals) if len(vals) > 1 else 0.0)
                labels.append(fmt.format(mv))
        ax.bar(xs, means, w - 0.015, yerr=stds, capsize=3, color=COL[m], label=NAME[m])
        all_means += [mm for mm in means if mm > 0]
        for xv, mv, lbl in zip(xs, means, labels):
            ax.text(xv, mv + 0.02 * max(1, max(all_means or [1])), lbl, ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(CONDS)))
    ax.set_xticklabels(["A: nominal", "B: jamming", "C: relay failure\n(trained on)", "D: mobile jammer\n+ failure (UNSEEN)"])
    ax.set_ylabel(ylabel)
    style(ax)
    ax.legend(loc="upper center", frameon=False, fontsize=9, ncol=4, bbox_to_anchor=(0.5, -0.18))
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, fname), dpi=200); plt.close(fig)


# ---------------- Figure 1: final delivery ratio on every condition (retention + unseen D)
grouped_bar("pdr", "On-time delivery ratio (eval)",
            "Final policy (after A→B→C) tested on all conditions, mean ± std over 3 seeds",
            "fig_retention.png")

# ---------------- Figure 2: delay (undefined with zero delivery -- see mask_zero_delivery)
grouped_bar("delay", "Mean delay (fraction of deadline)",
            "Delay / reliability by condition, mean ± std over 3 seeds",
            "fig_delay.png", mask_zero_delivery=True)

# ---------------- Figure 3: energy (undefined with zero delivery -- see mask_zero_delivery)
grouped_bar("energy_per_pkt", "Energy per delivered packet (normalized)",
            "Energy efficiency by condition, mean ± std over 3 seeds",
            "fig_energy.png", mask_zero_delivery=True)

# ---------------- Figure 4: adaptation trajectory around the B->C transition
fig, ax = plt.subplots(figsize=(10, 5.2))
switch_slot = 100
for m in ["finetune", "continual"]:
    series = np.array([R["per_seed"][s]["transition_BC"][m]["pdr_series"] for s in SEEDS])
    mean, std = series.mean(0), series.std(0)
    x = np.arange(len(mean))
    ax.plot(x, mean, color=COL[m], lw=2, label=NAME[m])
    ax.fill_between(x, mean - std, mean + std, color=COL[m], alpha=0.15)
h_series = np.array(R["heuristic_transition_BC"]["pdr_series"])
ax.plot(np.arange(len(h_series)), h_series, color=COL["heuristic"], lw=2, ls="--", label=NAME["heuristic"])
ax.axvline(switch_slot, color=MUTED, lw=1, ls=":")
ax.text(switch_slot + 2, 0.02, "B → C transition", color=MUTED, fontsize=9)
ax.set_xlabel("Mission slot (policy frozen, condition switches mid-mission)")
ax.set_ylabel("Sliding-window delivery ratio")
ax.set_ylim(0, 1.05)
style(ax)
ax.legend(loc="lower right", frameon=False, fontsize=9)
ax.set_title("In-mission adaptation trajectory, mean ± std over 3 seeds (M3)", loc="left", color=INK, fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig_adaptation.png"), dpi=200); plt.close(fig)

# ---------------- Figure 5: forgetting (CL metric, M4) across A and B
fig, ax = plt.subplots(figsize=(8, 4.8))
w = 0.25
for j, m in enumerate(["scratch", "finetune", "continual"]):
    forgets = []
    for s in SEEDS:
        M = R["per_seed"][s]["matrix"][m]
        F = [max(M[k][c]["pdr"] for k in M) - M["C"][c]["pdr"] for c in ("A", "B")]
        forgets.append(np.mean(F))
    xs = j - w
    ax.bar(j, np.mean(forgets), w * 2 - 0.05, yerr=np.std(forgets), capsize=4, color=COL[m], label=NAME[m])
    ax.text(j, np.mean(forgets) + 0.01, f"{np.mean(forgets):.2f}", ha="center", fontsize=9, color=INK)
ax.set_xticks(range(3)); ax.set_xticklabels([NAME[m] for m in ["scratch", "finetune", "continual"]])
ax.axhline(0, color=MUTED, lw=1)
ax.set_ylabel("Forgetting F (mean over A, B): best-ever PDR − final PDR")
style(ax)
ax.set_title("Catastrophic forgetting after training through C, mean ± std over 3 seeds", loc="left", color=INK, fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig_forgetting.png"), dpi=200); plt.close(fig)

# ---------------- summary table (numbers for the report, not invented)
rows = []
for m in METHODS:
    if m == "heuristic":
        pdr_c = [R["heuristic"]["C"]["pdr"]]
        pdr_d = [R["heuristic"]["D"]["pdr"]]
        forgetting = [0.0]
        commdrop = [R["heuristic_commdrop"]["pdr"]]
        comm_overhead = [R["heuristic"]["C"]["comm_overhead"]]
    else:
        pdr_c, pdr_d, forgetting, commdrop, comm_overhead = [], [], [], [], []
        for s in SEEDS:
            M = R["per_seed"][s]["matrix"][m]
            pdr_c.append(M["C"]["C"]["pdr"])
            pdr_d.append(M["C"]["D"]["pdr"])
            F = [max(M[k][c]["pdr"] for k in M) - M["C"][c]["pdr"] for c in ("A", "B")]
            forgetting.append(float(np.mean(F)))
            if m in R["per_seed"][s]["commdrop"]:
                commdrop.append(R["per_seed"][s]["commdrop"][m]["pdr"])
            comm_overhead.append(M["C"]["C"]["comm_overhead"])
    # M3 recovery metrics (B->C transition); scratch has no transition_BC (never saw B)
    if m == "heuristic":
        t_rec = [R["heuristic_transition_BC"]["t_rec"]]
        dip_depth = [R["heuristic_transition_BC"]["dip_depth"]]
        resil_loss = [R["heuristic_transition_BC"]["resil_loss"]]
    elif m != "scratch":
        t_rec = [R["per_seed"][s]["transition_BC"][m]["t_rec"] for s in SEEDS]
        dip_depth = [R["per_seed"][s]["transition_BC"][m]["dip_depth"] for s in SEEDS]
        resil_loss = [R["per_seed"][s]["transition_BC"][m]["resil_loss"] for s in SEEDS]
    else:
        t_rec, dip_depth, resil_loss = [], [], []
    t_rec_known = [t for t in t_rec if t is not None]
    rows.append(dict(method=NAME[m],
                      pdr_C_mean=float(np.mean(pdr_c)), pdr_C_std=float(np.std(pdr_c)),
                      pdr_D_mean=float(np.mean(pdr_d)), pdr_D_std=float(np.std(pdr_d)),
                      forgetting_mean=float(np.mean(forgetting)), forgetting_std=float(np.std(forgetting)),
                      commdrop_mean=(float(np.mean(commdrop)) if commdrop else None),
                      comm_overhead_mean=float(np.mean(comm_overhead)),
                      t_rec_mean=(float(np.mean(t_rec_known)) if t_rec_known else None),
                      t_rec_never_pct=(100.0 * (len(t_rec) - len(t_rec_known)) / len(t_rec) if t_rec else None),
                      dip_depth_mean=(float(np.mean(dip_depth)) if dip_depth else None),
                      resil_loss_mean=(float(np.mean(resil_loss)) if resil_loss else None)))
json.dump(rows, open(os.path.join(RESULTS, "summary_main.json"), "w"), indent=1, default=float)

print(f"{'method':28s} {'PDR_C':>12s} {'PDR_D':>12s} {'forget':>12s} {'commdrop':>9s} {'overhead':>10s} "
      f"{'t_rec':>8s} {'dip':>6s}")
for r in rows:
    cd = "-" if r["commdrop_mean"] is None else f"{r['commdrop_mean']:.3f}"
    tr = "-" if r["t_rec_mean"] is None else f"{r['t_rec_mean']:.0f}"
    dp = "-" if r["dip_depth_mean"] is None else f"{r['dip_depth_mean']:.2f}"
    print(f"{r['method']:28s} {r['pdr_C_mean']:.3f}±{r['pdr_C_std']:.2f} "
          f"{r['pdr_D_mean']:.3f}±{r['pdr_D_std']:.2f} {r['forgetting_mean']:6.3f}±{r['forgetting_std']:.2f} "
          f"{cd:>9s} {r['comm_overhead_mean']:.2e} {tr:>8s} {dp:>6s}")

# ---------------- Figure 6: recovery time (M3) after the B->C transition
fig, ax = plt.subplots(figsize=(7.5, 4.6))
rm = [(m, r) for m, r in zip(METHODS, rows) if r["t_rec_mean"] is not None]
xs = np.arange(len(rm))
vals = [r["t_rec_mean"] for m, r in rm]
cols = [COL[m] for m, r in rm]
ax.bar(xs, vals, 0.5, color=cols)
rm = [r for m, r in rm]
for x, r in zip(xs, rm):
    label = f"{r['t_rec_mean']:.0f} slots" + (f"\n({r['t_rec_never_pct']:.0f}% never)" if r["t_rec_never_pct"] else "")
    ax.text(x, r["t_rec_mean"] + 1, label, ha="center", fontsize=8.5, color=INK)
ax.set_xticks(xs); ax.set_xticklabels([r["method"] for r in rm])
ax.set_ylabel("Slots to recover to 90% of pre-change PDR (M3)")
style(ax)
ax.set_title("Recovery time after the B→C transition", loc="left", color=INK, fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig_recovery.png"), dpi=200); plt.close(fig)

print("\nSaved: fig_retention.png, fig_delay.png, fig_energy.png, fig_adaptation.png, fig_forgetting.png, "
      "fig_recovery.png, summary_main.json")
