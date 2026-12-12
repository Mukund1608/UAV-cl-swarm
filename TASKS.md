# Project 2 – Task Board
Final report + code due: **Sun Dec 13** · Interview: **Tue Dec 15**

Status: ⬜ To do · 🟨 In progress · 🔍 In review · ✅ Done
Owners are a proposal — change them as you agree.

## Code & experiments
| # | Task | Owner | Status | Branch / PR | Notes |
|---|------|-------|--------|-------------|-------|
| C1 | Restructure into `src/`, `experiments/`, `results/`, `figures/`; add `config/default.yaml` + `requirements.txt` | Mukund | ⬜ | setup | Start from `prelim_code/` |
| C2 | Redesign conditions so they conflict (fine-tuning must forget A/B after C) | Mukund | ⬜ | conditions | **Blocks C4–C6.** See CLAUDE.md |
| C3 | Add missing metrics: in-mission recovery time / dip depth / resilience loss (before/during/after windows), forward transfer, comm overhead, mobility share κ_mob | Daniel | ⬜ | metrics | Definitions in docs/task2_metrics.md; can run in parallel with C2 |
| C4 | Full runs: 5 seeds, all baselines, unseen D, communication-constrained case | Mukund | ⬜ | experiments | Needs C2 + C3 |
| C5 | Ablations: no EWC, no replay, IPPO (no central critic) | Daniel | ⬜ | ablations | Needs C2 + C3 |
| C6 | All plots: delivery, delay/reliability, adaptation trajectory, energy, CL metric across transitions | Mukund | ⬜ | plots | Needs C4 |

## Report
| # | Section | Owner | Status | Notes |
|---|---------|-------|--------|-------|
| R1 | Task 1 – System model (update docs/task1 to match the code) | Daniel | ⬜ | Mismatch list in CLAUDE.md |
| R2 | Task 2 – Metrics (keep only what's implemented) | Daniel | ⬜ | |
| R3 | Task 3 – MARL + continual-learning design (POMDP, EWC, replay, detector, knowledge sharing) | Mukund | ⬜ | Based on docs/task3_design.md |
| R4 | Task 4 – Simulation setup + results | Mukund | ⬜ | Needs C6 |
| R5 | Task 5 – Analysis, ablation, when CL beats retraining, when online adaptation is unsafe, one capability toward general autonomy | Daniel | ⬜ | Needs C4 + C5 |
| R6 | Limitations + references | Daniel | ⬜ | Cite Wang et al., TensorFlow, NumPy, Matplotlib |
| R7 | README: how to reproduce each figure | Mukund | ⬜ | Required by the assignment |
| R8 | Final read-through of the whole report | Both | ⬜ | Sat night |

## Log (who did what)
- 2026-10-15 – Both: project proposal / pitch (MAPPO + EWC + replay + change detection)
- 2026-11-15 – Mukund: preliminary simulator, MAPPO, baselines, first results (`prelim_code/`)
- 2026-11-16 – Mukund: preliminary implementation report for Daniel
- 2026-11-17 – Both: progress presentation
