"""
Quick tuning check (temporary, not part of the final suite): train just the
continual branch (A->B->C) at a given EWC lambda / replay beta, 1 seed, full
iteration budget, and report whether B's score survives training through C.
Usage: python _tune_ewc.py <lambda> <beta>
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config as CFG
from mappo import ContinualMAPPO

lam, beta = float(sys.argv[1]), float(sys.argv[2])
SEED = 0
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s] lam={lam} beta={beta}", *a, flush=True)


def eval_all(agent):
    return {c: agent.evaluate(c, CFG.EVAL_EPS) for c in CFG.EVAL_CONDS}


ag = ContinualMAPPO(seed=SEED, ewc=True, replay=True, detect=True,
                     ewc_lambda=lam, replay_beta=beta, lr=CFG.ACTOR_LR)
it = 0
for cond in CFG.SEQ:
    for k in range(CFG.ITERS[cond]):
        B, s = ag.rollout(cond, seed=SEED * 10000 + it + k)
        if ag.check_change(s["detect_stat"], it + k):
            ag.consolidate()
        ag.update(B)
    it += CFG.ITERS[cond]
    m = eval_all(ag)
    log(f"after {cond}", {c: round(v["pdr"], 3) for c, v in m.items()})
    if cond == "B":
        b_after_b = m["B"]["pdr"]
    if cond == "C":
        b_after_c = m["B"]["pdr"]
        c_score = m["C"]["pdr"]

print()
print(f"lam={lam} beta={beta}: B after-B={b_after_b:.3f}  B after-C={b_after_c:.3f}  "
      f"drop={b_after_b - b_after_c:.3f}  C score={c_score:.3f} (should stay reasonably high -- "
      f"if near 0, the EWC/replay penalty is too strong and froze learning)")
