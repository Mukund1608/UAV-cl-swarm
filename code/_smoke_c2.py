"""
Smoke test for the C2 condition redesign (temporary, not part of the final suite).

Question: with env.py's edited conditions (B's jammer on UAV2's slot, broadband;
C fails only UAV3), does plain naive fine-tuning (no EWC/replay/detector) actually
forget A and/or B after training through C? One seed, same iteration budget as the
Nov 15 preliminary run (A:60, B:40, C:40), so the result is comparable to the old
0.95/0.92/0.95 numbers.
"""
import json, time
from mappo import ContinualMAPPO

ITERS = {"A": 60, "B": 40, "C": 40}
EVAL_CONDS = ["A", "B", "C", "D"]
EVAL_EPS = 4
SEED = 0
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def eval_all(agent):
    return {c: agent.evaluate(c, EVAL_EPS) for c in EVAL_CONDS}


def train(agent, cond, iters, it0):
    for k in range(iters):
        B, s = agent.rollout(cond, seed=SEED * 10000 + it0 + k)
        agent.update(B)
    return it0 + iters


ag = ContinualMAPPO(seed=SEED)   # ewc=False, replay=False, detect=False -> naive fine-tuning
it = train(ag, "A", ITERS["A"], 0)
mA = eval_all(ag)
log("after A", {c: round(v["pdr"], 3) for c, v in mA.items()})

it = train(ag, "B", ITERS["B"], it)
mB = eval_all(ag)
log("after B", {c: round(v["pdr"], 3) for c, v in mB.items()})

it = train(ag, "C", ITERS["C"], it)
mC = eval_all(ag)
log("after C", {c: round(v["pdr"], 3) for c, v in mC.items()})

result = dict(after_A=mA, after_B=mB, after_C=mC)
json.dump(result, open("_smoke_c2_result.json", "w"), default=float, indent=1)

print()
print("Forgetting check (naive fine-tuning, no EWC/replay/detector):")
print(f"  A: after-A={mA['A']['pdr']:.3f}  after-C={mC['A']['pdr']:.3f}  drop={mA['A']['pdr']-mC['A']['pdr']:.3f}")
print(f"  B: after-B={mB['B']['pdr']:.3f}  after-C={mC['B']['pdr']:.3f}  drop={mB['B']['pdr']-mC['B']['pdr']:.3f}")
log("done")
