"""
Main experiment (task 4): A -> B -> C for all 4 methods, multiple seeds, tested on
A-D plus the communication-constrained case. Builds on run_prelim.py's pattern; the
difference is the (now-validated) redesigned conditions, multiple seeds, and the two
metrics C3 added (comm_overhead comes through automatically via evaluate_policy;
recovery/dip/resilience-loss is computed separately below for the B->C transition,
where the forgetting conflict actually lives).

Settings come from config.py at the repo root, not hardcoded here.
"""
import json, time, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config as CFG
from mappo import ContinualMAPPO, evaluate_policy
from env import heuristic_policy

t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:7.0f}s]", *a, flush=True)


def eval_all(agent):
    return {c: agent.evaluate(c, CFG.EVAL_EPS) for c in CFG.EVAL_CONDS}


def train(agent, cond, iters, it0, seed, detect=False):
    for k in range(iters):
        B, s = agent.rollout(cond, seed=seed * 10000 + it0 + k)
        if detect and agent.check_change(s["detect_stat"], it0 + k):
            log(f"  change detected at iter {it0 + k} (condition {cond} started at {it0})")
            agent.consolidate()
        agent.update(B)
    return it0 + iters


def run_seed(seed):
    log(f"=== seed {seed} ===")
    R = {"matrix": {}, "detections": {}, "commdrop": {}, "transition_BC": {}}

    # shared phase A (continual agent; EWC/replay/detect only act at a detected change)
    cl = ContinualMAPPO(seed=seed, ewc=True, replay=True, detect=True,
                         ewc_lambda=CFG.EWC_LAMBDA, replay_beta=CFG.REPLAY_BETA,
                         lr=CFG.ACTOR_LR)
    it = train(cl, "A", CFG.ITERS["A"], 0, seed, detect=True)
    wA, cA = cl.actor.get_weights(), cl.critic.get_weights()
    mA = eval_all(cl)
    log("after A", {c: round(v["pdr"], 3) for c, v in mA.items()})

    # continual branch
    R["matrix"]["continual"] = {"A": mA}
    for cond in CFG.SEQ[1:]:
        it = train(cl, cond, CFG.ITERS[cond], it, seed, detect=True)
        R["matrix"]["continual"][cond] = eval_all(cl)
        log("continual after", cond, {c: round(v["pdr"], 3) for c, v in R["matrix"]["continual"][cond].items()})
    R["detections"]["continual"] = cl.detections
    R["commdrop"]["continual"] = cl.evaluate("C", CFG.EVAL_EPS, comm_drop=CFG.COMM_DROP)
    R["transition_BC"]["continual"] = cl.evaluate_transition("B", "C", episodes=CFG.EVAL_EPS)

    # naive fine-tuning (same phase-A weights, no EWC/replay/detect)
    ft = ContinualMAPPO(seed=seed, lr=CFG.ACTOR_LR)
    ft.actor.set_weights(wA); ft.critic.set_weights(cA)
    R["matrix"]["finetune"] = {"A": mA}
    it = CFG.ITERS["A"]
    for cond in CFG.SEQ[1:]:
        it = train(ft, cond, CFG.ITERS[cond], it, seed)
        R["matrix"]["finetune"][cond] = eval_all(ft)
        log("finetune after", cond, {c: round(v["pdr"], 3) for c, v in R["matrix"]["finetune"][cond].items()})
    R["commdrop"]["finetune"] = ft.evaluate("C", CFG.EVAL_EPS, comm_drop=CFG.COMM_DROP)
    R["transition_BC"]["finetune"] = ft.evaluate_transition("B", "C", episodes=CFG.EVAL_EPS)

    # retrain from scratch (fresh network per new condition)
    R["matrix"]["scratch"] = {"A": mA}
    it = CFG.ITERS["A"]
    sc = None
    for cond in CFG.SEQ[1:]:
        sc = ContinualMAPPO(seed=seed + 1, lr=CFG.ACTOR_LR)
        it = train(sc, cond, CFG.ITERS[cond], it, seed)
        R["matrix"]["scratch"][cond] = eval_all(sc)
        log("scratch after", cond, {c: round(v["pdr"], 3) for c, v in R["matrix"]["scratch"][cond].items()})
    # sc now holds the C-only network; no meaningful B->C transition test (never saw B)

    return R


if __name__ == "__main__":
    R = {"seeds": CFG.SEEDS, "iters": CFG.ITERS, "per_seed": {}}

    # heuristic baseline: not trained, run once (not seed-dependent)
    R["heuristic"] = {c: evaluate_policy(heuristic_policy, c, CFG.EVAL_EPS) for c in CFG.EVAL_CONDS}
    R["heuristic_commdrop"] = evaluate_policy(heuristic_policy, "C", CFG.EVAL_EPS, comm_drop=CFG.COMM_DROP)
    R["heuristic_transition_BC"] = __import__("mappo").evaluate_transition(
        heuristic_policy, "B", "C", episodes=CFG.EVAL_EPS)
    log("heuristic", {c: round(v["pdr"], 3) for c, v in R["heuristic"].items()})

    for seed in CFG.SEEDS:
        R["per_seed"][seed] = run_seed(seed)
        json.dump(R, open(os.path.join(os.path.dirname(__file__), "..", "results", "results_main.json"), "w"),
                   default=float, indent=1)
        log(f"saved after seed {seed}")

    log("done")
