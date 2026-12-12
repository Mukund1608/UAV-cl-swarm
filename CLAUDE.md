# Project context for Claude Code

## What this is
ECE 627/527 (AI-Based Wireless Network Design, UMass Amherst, Fall 2026, Dr. Beatriz Lorenzo) — **Project 2: AGI-Aligned Continual AI for Resilient UAV Swarms**. A two-person group project (Mukund Jeedigunta, Daniel Zhang).

- **Final report + code due: Sunday, Dec 13, 2026** (Gradescope, one report per group)
- **Final interview / presentation: Tuesday, Dec 15, 2026** — both students must be able to explain every implementation and design choice.

The full assignment is `docs/assignment/ECE_627_527_project_2.pdf`. Read it first; it is the grading rubric (Tasks 1–5, 100 points).

## Approach the group chose
Multi-agent RL with **MAPPO** (centralized training, decentralized execution) plus continual learning:
- One **shared actor** for all UAVs (parameter sharing), acting on each UAV's local observation
- A **central critic** that sees all UAVs' observations (training only)
- **EWC** (Elastic Weight Consolidation) + a **replay memory** with a KL penalty to prevent forgetting
- A **CUSUM change detector** that triggers consolidation when conditions change
- Python + TensorFlow (CPU), custom 2-D simulator

## What already exists (read in this order)
1. `docs/task1_system_model.md` — written system model (submitted as Homework; must be updated to match the code)
2. `docs/task2_metrics.md` — written metric definitions (submitted as Homework)
3. `docs/task3_design.md` — learning architecture + how it maps to the code
4. `docs/preliminary_results.md` — what was run on Nov 15, results, and known problems
5. `prelim_code/` — the working preliminary implementation (see below)
6. `TASKS.md` — the task board: what's left, who owns it, status

### `prelim_code/` files
| File | What it does |
|---|---|
| `env.py` | Simulator: 6 UAVs, 20 sensors, 1 base station, 1 km × 1 km; conditions A–D; reward; static/reactive baseline `heuristic_policy` |
| `mappo.py` | `ContinualMAPPO`: shared actor, central critic, PPO update, EWC, replay+KL, CUSUM detector, evaluation |
| `run_prelim.py` | Main preliminary experiment: A → B → C for all methods, test on A–D (continual uses λ=50, β=2) |
| `run_prelim_lib.py`, `tune_prelim.py` | Re-run only the continual method with chosen λ, β (`python tune_prelim.py 5 0.5`) |
| `plot_prelim.py` | Makes `fig_adaptation.png`, `fig_retention.png`, `summary_prelim.json` from the saved JSON |
| `results_*.json` | Saved preliminary results (plots work without retraining) |

Run from inside `prelim_code/`. Needs `tensorflow-cpu`, `numpy`, `matplotlib`. The full preliminary run takes ~10 min on a 2-core CPU; the tuned run ~5 min.

## The single most important open problem
**Conditions A, B, C do not conflict.** Naive fine-tuning scored 0.95 / 0.92 / 0.95 on A / B / C after training on all three — it forgot almost nothing. Until a policy trained on C does clearly worse on A or B, the project cannot show that continual learning helps, which is its central claim. Redesigning the conditions (TASKS.md item C2) blocks the final experiments. Ideas: make the best action in one condition bad in another (e.g., in B the jammer sits on the channel/position that was best in A; in C the relay UAV that A/B relied on fails, so the old route is now invalid), or change which channels are clean between conditions.

## Known mismatches between the written Task 1 and the code
The Homework write-up (docs/task1_system_model.md) describes a slightly different model than `env.py` implements. The final report must describe what the code actually does (or the code must change):
- Movement: write-up says 8 directions + hover (9); code has N/S/E/W/hover (5), 25 m per slot
- Channel: write-up uses a probabilistic LoS air-to-ground model; code uses log-distance path loss (exponent 2.5, ~15 dB SNR at 300 m / 20 dBm)
- Power: 3 levels in both (code: 20/15/10 dBm)
- Packets: code uses a fluid model (fractional packets, 0.5 Mbit), 8-slot deadline, Poisson 0.25 pkt/sensor/slot
- Bandwidth: code splits the 3 MHz base-station uplink with the closed-form price b_i = w_i/μ, μ = Σw/B (w = queue backlog), from Homework 3(a)
- Reward weights in code: w = (1.0, 0.2, 0.1, 0.2) for (delivery, delay, energy, risk)
- No collision avoidance in code
- Conditions in code: A nominal; B static jammer at (400, 500) on channels 0–1; C UAVs 1 and 4 fail; D (unseen) jammer circles and sweeps channel pairs every 10 slots + UAV 0 fails

## Final submission requirements (from the assignment)
- One report: system model/formulation, AI method, simulation setup, results, analysis, **limitations**, **references**
- Complete source code + **configuration files** + a **short README explaining how to reproduce the main figures**
- Cite all external code/libraries (TensorFlow, NumPy, Matplotlib) and the reference paper: N. Wang, Y. Wu, B. Lorenzo, S. Samarakoon, B. Liu, "Deep Lifelong Learning for Adaptive Semantic-Aware Content Reuse in UAV-Assisted Metaverse," IEEE TMC, vol. 25, no. 7, pp. 10847–10863, July 2026
- Keep the simulation small and the comparison correct and reproducible

## How to work in this repo
- `TASKS.md` is the single source of truth. Update the task's status and add a line to its Log in the same change as the work.
- One git branch per task (e.g. `conditions`, `metrics`), merged through a pull request the other teammate reviews. Never commit straight to `main`.
- Keep compute modest: two CPU cores, no GPU. Prefer fewer, correct runs (5 seeds) over large sweeps. Save every result to `results/` as JSON so plots can be regenerated without retraining.
- Explain *why* when changing design choices — both students must defend them in the interview.
- Don't invent results. Every number in the report must come from a saved results file.
