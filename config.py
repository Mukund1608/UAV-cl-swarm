"""
Experiment configuration (C1, minimal version).

The knobs that used to be hardcoded constants scattered across run_prelim.py /
tune_prelim.py / mappo.py defaults, collected in one place so changing a seed
count or a lambda/beta doesn't mean editing code. experiments/*.py import this.
"""

# Condition sequence and training budget (slots of training per condition,
# matched to the Nov 15 preliminary run so results stay comparable).
SEQ = ["A", "B", "C"]
ITERS = {"A": 60, "B": 40, "C": 40}

# Evaluation
EVAL_CONDS = ["A", "B", "C", "D"]   # D is unseen: evaluated, never trained on
EVAL_EPS = 4
COMM_DROP = 0.5                     # neighbor-info-missing probability for the
                                     # communication-constrained eval case

# Seeds. SEED is for one-off / smoke-test runs; SEEDS is the trimmed C4 budget
# (2-3 seeds instead of the original plan's 5, given the Dec 13 deadline).
SEED = 0
SEEDS = [0, 1, 2]

# Continual MAPPO (EWC + replay). These are the "tuned" values from the Nov 15
# preliminary run (docs/preliminary_results.md) -- the strong setting
# (lambda=50, beta=2) froze the policy and couldn't learn new conditions.
EWC_LAMBDA = 5.0
REPLAY_BETA = 0.5

# PPO / learning rates (mappo.py defaults, surfaced here for visibility; pass
# explicitly to ContinualMAPPO(...) rather than editing mappo.py per run).
ACTOR_LR = 3e-4
CRITIC_LR = 1e-3
