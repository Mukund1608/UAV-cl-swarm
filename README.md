# UAV-CL-Swarm

Continual multi-agent RL for resilient UAV swarms (ECE 627/527 Project 2, Fall 2026).
MAPPO (shared actor, central critic) with EWC + replay + a CUSUM change detector,
evaluated against static/reactive, retrain-from-scratch, and naive-fine-tuning
baselines as the swarm is exposed to jamming and relay-failure conditions in
sequence, plus an unseen condition and a communication-constrained case.

## Repo layout

Two top-level folders: `code/` (everything runnable) and `documents/` (everything
written or plotted). `README.md` and `CLAUDE.md` stay at the root as usual.

## Setup

```
cd code
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Needs `tensorflow-cpu`, `numpy`, `matplotlib`, `pyyaml` (pinned versions in
`code/requirements.txt`). CPU only, no GPU required.

## Reproducing the results

Run everything from inside `code/` with the `.venv` active. `code/config.py`
holds every run's settings — seeds, iteration budgets, EWC λ/β, eval episodes —
edit it there, not inside the scripts.

**1. Main experiment** — all 4 methods, 3 seeds, A→B→C, evaluated on A-D plus the
communication-constrained case:
```
cd code
python run_main.py
```
Saves `documents/figures/results_main.json`. Takes roughly 55-65 minutes on 2 CPU cores.

**2. Ablations** — no-EWC and no-replay variants (1 seed; time-constrained, see
Limitations below):
```
python run_ablations.py
```
Saves `documents/figures/results_ablations.json`. ~15-20 minutes.

**3. Mobility-vs-communication tradeoff** — supplementary measurement (1 seed):
```
python run_mobility.py
```
Saves `documents/figures/results_mobility.json`. ~15-20 minutes.

**4. Plots and summary table** — no training involved, just reads the JSON above:
```
python plot_main.py       # fig_retention, fig_delay, fig_energy, fig_adaptation,
                           # fig_forgetting, fig_recovery, summary_main.json
python plot_mobility.py   # fig_mobility
python plot_ablations.py  # fig_ablation
```
All figures land in `documents/figures/`.

## Layout

| Path | What it is |
|---|---|
| `code/env.py` | Simulator: 6 UAVs, 20 sensors, 1 base station; conditions A (nominal), B (jamming), C (relay failure), D (unseen) |
| `code/mappo.py` | `ContinualMAPPO`: shared actor, central critic, PPO, EWC, replay, CUSUM detector, evaluation |
| `code/run_main.py` | Task 4: full A→B→C runs for all methods |
| `code/run_ablations.py` | Task 5: no-EWC / no-replay ablation |
| `code/run_mobility.py` | Mobility-vs-communication tradeoff measurement |
| `code/plot_main.py`, `plot_mobility.py`, `plot_ablations.py` | Figures and summary table from the saved JSON |
| `code/_smoke_c2.py`, `_tune_ewc.py` | Diagnostic scripts used while validating the condition redesign and the consolidation-timing fix; not part of the main pipeline |
| `code/config.py`, `requirements.txt` | All run settings and pinned dependencies |
| `documents/figures/` | All generated figures and result JSON from the scripts above |
| `documents/figures/preliminary_nov15/` | Frozen Nov 15 preliminary results (different, simpler conditions) — kept for provenance, not reproduced by the scripts above |
| `documents/` (rest) | Assignment PDF, system model, metrics definitions, design docs, TASKS.md, PROGRESS.md |

## Limitations

- This codebase has real run-to-run variance from TensorFlow nondeterminism even
  with a fixed seed (see `documents/preliminary_results.md`); re-running will not
  give identical numbers.
- The main experiment (task 4) uses 3 seeds; the ablation and mobility
  measurements use 1 seed each, due to time constraints on the Dec 13 deadline —
  reported as single-seed results, not averaged.
- Condition B's jammer power and condition C's failure set (UAV3 + UAV5) were
  specifically tuned so naive fine-tuning actually forgets across the A→B→C
  sequence; see `documents/superpowers/specs/2026-12-10-c2-conditions-redesign-design.md`
  for why the original design didn't produce a real conflict.

## References

- N. Wang, Y. Wu, B. Lorenzo, S. Samarakoon, B. Liu, "Deep Lifelong Learning for
  Adaptive Semantic-Aware Content Reuse in UAV-Assisted Metaverse," IEEE
  Transactions on Mobile Computing, vol. 25, no. 7, pp. 10847-10863, July 2026.
- TensorFlow, NumPy, Matplotlib (see `code/requirements.txt` for versions).
