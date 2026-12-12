"""
Preliminary sequential experiment (progress presentation).
Sequence: A (nominal) -> B (jamming) -> C (relay failure); D (mobile jammer + failure) is unseen.
Methods: reactive heuristic, retrain-from-scratch, naive fine-tuning, continual MAPPO (EWC + replay + CUSUM).
One seed, short training budget -> preliminary numbers only.
"""
import json, time, sys
import numpy as np
from mappo import ContinualMAPPO, evaluate_policy
from env import heuristic_policy

ITERS = {"A": 60, "B": 40, "C": 40}
SEQ = ["A", "B", "C"]
EVAL_CONDS = ["A", "B", "C", "D"]
EVAL_EPS = 4
SEED = 0
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def eval_all(agent):
    return {c: agent.evaluate(c, EVAL_EPS) for c in EVAL_CONDS}


def train(agent, cond, iters, it0, curve, detect=False):
    for k in range(iters):
        B, s = agent.rollout(cond, seed=SEED * 10000 + it0 + k)
        if detect and agent.check_change(s["detect_stat"], it0 + k):
            log(f"  change detected at iter {it0 + k} (condition {cond} started at {it0})")
            agent.consolidate(steps_back=1)
        agent.update(B)
        curve.append(dict(it=it0 + k, cond=cond, **{x: float(s[x]) for x in ("pdr", "ret", "delay", "energy_per_pkt")}))
    return it0 + iters


R = {"curves": {}, "matrix": {}, "detections": {}, "heuristic": {}}

# ---- heuristic baseline
R["heuristic"] = {c: evaluate_policy(heuristic_policy, c, EVAL_EPS) for c in EVAL_CONDS}
R["heuristic_commdrop"] = evaluate_policy(heuristic_policy, "C", EVAL_EPS, comm_drop=0.5)
log("heuristic", {c: round(v["pdr"], 3) for c, v in R["heuristic"].items()})

# ---- shared phase A (continual agent; flags only act at a detected change)
cl = ContinualMAPPO(seed=SEED, ewc=True, replay=True, detect=True)
curve_A = []
it = train(cl, "A", ITERS["A"], 0, curve_A, detect=True)
wA = cl.actor.get_weights(); cA = cl.critic.get_weights()
mA = eval_all(cl)
log("after A", {c: round(v["pdr"], 3) for c, v in mA.items()})

# ---- continual branch
R["curves"]["continual"] = list(curve_A); R["matrix"]["continual"] = {"A": mA}
for cond in SEQ[1:]:
    it = train(cl, cond, ITERS[cond], it, R["curves"]["continual"], detect=True)
    R["matrix"]["continual"][cond] = eval_all(cl)
    log("continual after", cond, {c: round(v["pdr"], 3) for c, v in R["matrix"]["continual"][cond].items()})
R["detections"]["continual"] = cl.detections
R["continual_commdrop"] = cl.evaluate("C", EVAL_EPS, comm_drop=0.5)

# ---- naive fine-tuning branch (same A weights, no EWC / replay)
ft = ContinualMAPPO(seed=SEED)
ft.actor.set_weights(wA); ft.critic.set_weights(cA)
R["curves"]["finetune"] = list(curve_A); R["matrix"]["finetune"] = {"A": mA}
it = ITERS["A"]
for cond in SEQ[1:]:
    it = train(ft, cond, ITERS[cond], it, R["curves"]["finetune"])
    R["matrix"]["finetune"][cond] = eval_all(ft)
    log("finetune after", cond, {c: round(v["pdr"], 3) for c, v in R["matrix"]["finetune"][cond].items()})
R["finetune_commdrop"] = ft.evaluate("C", EVAL_EPS, comm_drop=0.5)

# ---- retrain from scratch (fresh network for each new condition)
R["curves"]["scratch"] = list(curve_A); R["matrix"]["scratch"] = {"A": mA}
it = ITERS["A"]
for cond in SEQ[1:]:
    sc = ContinualMAPPO(seed=SEED + 1)
    it = train(sc, cond, ITERS[cond], it, R["curves"]["scratch"])
    R["matrix"]["scratch"][cond] = eval_all(sc)
    log("scratch after", cond, {c: round(v["pdr"], 3) for c, v in R["matrix"]["scratch"][cond].items()})

R["iters"] = ITERS
json.dump(R, open("results_prelim.json", "w"), default=float, indent=1)
log("done")
