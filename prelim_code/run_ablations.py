"""
Task 5: ablations. Compares the full continual method against two stripped-down
versions - no EWC (replay+detector only) and no replay (EWC+detector only) - to
show which component is actually doing the retention work.

Phase A is trained once per seed and its weights cloned into both ablation
variants: during A, no consolidation has happened yet (self.fisher is None,
replay buffer empty), so the EWC/replay loss terms are inactive regardless of
which flags are set - training A is identical either way, so there's no point
paying for it twice.
"""
import json, time, os, sys, copy
import config as CFG
from mappo import ContinualMAPPO

t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:7.0f}s]", *a, flush=True)


def eval_all(agent):
    return {c: agent.evaluate(c, CFG.EVAL_EPS) for c in CFG.EVAL_CONDS}


def train(agent, cond, iters, it0, seed, detect=False):
    for k in range(iters):
        B, s = agent.rollout(cond, seed=seed * 10000 + it0 + k)
        if detect and agent.check_change(s["detect_stat"], it0 + k):
            agent.consolidate()
        agent.update(B)
    return it0 + iters


def run_seed(seed):
    log(f"=== seed {seed} ===")
    R = {}

    shared = ContinualMAPPO(seed=seed, ewc=True, replay=True, detect=True,
                             ewc_lambda=CFG.EWC_LAMBDA, replay_beta=CFG.REPLAY_BETA,
                             lr=CFG.ACTOR_LR)
    it = train(shared, "A", CFG.ITERS["A"], 0, seed, detect=True)
    wA, cA = shared.actor.get_weights(), shared.critic.get_weights()
    mA = eval_all(shared)
    log("after A", {c: round(v["pdr"], 3) for c, v in mA.items()})

    for name, kw in [("no_ewc", dict(ewc=False, replay=True)),
                      ("no_replay", dict(ewc=True, replay=False))]:
        ag = ContinualMAPPO(seed=seed, detect=True, ewc_lambda=CFG.EWC_LAMBDA,
                             replay_beta=CFG.REPLAY_BETA, lr=CFG.ACTOR_LR, **kw)
        ag.actor.set_weights(wA); ag.critic.set_weights(cA)
        # inherit the shared agent's change-detector baseline/history from phase A -- a
        # freshly constructed agent's CUSUM baseline would otherwise reset at the start
        # of B, calibrated against an already-disrupted condition instead of true A, and
        # could fail to ever fire (silently degrading into plain fine-tuning)
        ag.cusum = copy.deepcopy(shared.cusum)
        ag.history = copy.deepcopy(shared.history)
        ag.detections = list(shared.detections)
        R[name] = {"A": mA}
        it2 = CFG.ITERS["A"]
        for cond in CFG.SEQ[1:]:
            it2 = train(ag, cond, CFG.ITERS[cond], it2, seed, detect=True)
            R[name][cond] = eval_all(ag)
            log(f"{name} after", cond, {c: round(v["pdr"], 3) for c, v in R[name][cond].items()})

    return R


if __name__ == "__main__":
    # 1 seed, not the 3-seed budget used for task 4 -- time-constrained; labeled as such
    ABLATION_SEEDS = CFG.SEEDS[:1]
    out_path = os.path.join(os.path.dirname(__file__), "..", "documents", "figures", "results_ablations.json")
    R = {"seeds": ABLATION_SEEDS, "iters": CFG.ITERS, "note": "1 seed only (time-constrained)", "per_seed": {}}
    for seed in ABLATION_SEEDS:
        R["per_seed"][seed] = run_seed(seed)
        json.dump(R, open(out_path, "w"), default=float, indent=1)
        log(f"saved after seed {seed}")
    log("done")
