# C1 — Restructure into src/experiments/config + requirements.txt (short design)

## Intent / why
`prelim_code/` was a one-shot script set for the Nov 17 progress presentation: hardcoded
constants (`ITERS`, `SEED`, `ewc_lambda`, `replay_beta`, condition sequence, reward weights),
no `requirements.txt`, no config file. The final submission requires "configuration files"
and a README that reproduces the main figures (assignment, Submission Instructions). C2's
redesigned conditions and C4's 5-seed sweeps both need to be driven by a config, not code
edits, or every experiment becomes a hand-edited one-off that's hard to defend as
reproducible in the interview.

## Goals
- Make every number that currently changes between experiment runs (condition sequence,
  iteration budgets, seeds, EWC λ, replay β, eval episodes) a config value, not a literal.
- Keep `prelim_code/`'s preliminary results citable and reproducible as-is.
- Satisfy the assignment's "configuration files" + "README to reproduce figures" requirement.

## Non-goals
- Not rewriting the MAPPO algorithm, the env's physics, or the observation space (that's C2
  and later tasks).
- Not touching `prelim_code/` itself.

## Anti-goals
- A config system so general it takes longer to build than the actual experiments.
- Breaking the ability to regenerate `fig_adaptation.png` / `fig_retention.png` from
  `results_prelim.json` without retraining (`docs/preliminary_results.md` and the Nov 17
  slides point at those exact files).

## Approach
One sensible way given the existing code and the time budget: lift `env.py`/`mappo.py`
near-verbatim into `src/`, parameterize the constants that currently live at module scope
into `config/default.yaml`, and add thin `experiments/` entry points that load a config path
and call into `src/`. `prelim_code/` stays untouched as the frozen Nov 17 record.

## Layout
```
src/            env.py, mappo.py            (parameterized: constants become ctor/config args)
experiments/    run_main.py                 (A->B->C->eval, like run_prelim.py but config-driven)
                tune.py                      (re-run continual branch only, like tune_prelim.py)
                ablations.py                 (no-EWC / no-replay / IPPO — C5)
config/         default.yaml                 (conditions, ITERS, seeds, lambda/beta, reward weights,
                                              eval episodes, n_seeds)
results/        *.json                       (committed — CLAUDE.md: every number must trace to one)
figures/        *.png
prelim_code/    unchanged
requirements.txt  tensorflow-cpu, numpy, matplotlib, pyyaml
README.md       how to reproduce each figure (R7)
```

## Decisions made now (my call, flagged for your check)
- `prelim_code/` is kept, not merged or deleted — it's cited by `docs/preliminary_results.md`.
- Config format is YAML (readable, one new dependency: PyYAML) over JSON/argparse-only.
- `results/*.json` are committed (small; needed so plots regenerate without retraining, per
  CLAUDE.md).

## What's left to the builder (me, at implementation time)
- Exact YAML schema (keys/nesting) — derive from what C2's new conditions and C4's 5-seed
  runs actually need once C2's design doc is final.
- Whether `ablations.py` is one script with flags or three — minor, decide while writing it.

## Branch
`setup`, per TASKS.md's existing Branch/PR column for C1. First step when implementation
starts: `git init`, add remote `https://github.com/Mukund1608/UAV-cl-swarm.git`, branch
`setup` — no commits/pushes without explicit sign-off each time.
