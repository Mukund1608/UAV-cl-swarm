"""
Supplementary measurement for task 5's required mobility-vs-communication
tradeoff (M8, kappa_mob): one representative seed, not the full 3-seed budget,
given time -- labeled as such in the output. Reuses the same A->B->C training
as run_main.py's continual/finetune branches, then measures the move-vs-hover
share steady-state vs. during the B->C recovery window.
"""
import json, time, os, sys
import config as CFG
from mappo import ContinualMAPPO
from env import heuristic_policy

SEED = CFG.SEEDS[0]
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:7.0f}s]", *a, flush=True)


def train(agent, cond, iters, it0, detect=False):
    for k in range(iters):
        B, s = agent.rollout(cond, seed=SEED * 10000 + it0 + k)
        if detect and agent.check_change(s["detect_stat"], it0 + k):
            agent.consolidate()
        agent.update(B)
    return it0 + iters


cl = ContinualMAPPO(seed=SEED, ewc=True, replay=True, detect=True,
                     ewc_lambda=CFG.EWC_LAMBDA, replay_beta=CFG.REPLAY_BETA, lr=CFG.ACTOR_LR)
it = train(cl, "A", CFG.ITERS["A"], 0, detect=True)
wA, cA = cl.actor.get_weights(), cl.critic.get_weights()
log("phase A done")
for cond in CFG.SEQ[1:]:
    it = train(cl, cond, CFG.ITERS[cond], it, detect=True)
log("continual trained through C")

ft = ContinualMAPPO(seed=SEED, lr=CFG.ACTOR_LR)
ft.actor.set_weights(wA); ft.critic.set_weights(cA)
it = CFG.ITERS["A"]
for cond in CFG.SEQ[1:]:
    it = train(ft, cond, CFG.ITERS[cond], it)
log("finetune trained through C")

R = {"seed": SEED, "note": "supplementary, 1 seed only (time-constrained), not the 3-seed budget"}
R["continual"] = cl.evaluate_transition("B", "C", episodes=CFG.EVAL_EPS)
R["finetune"] = ft.evaluate_transition("B", "C", episodes=CFG.EVAL_EPS)
R["heuristic"] = __import__("mappo").evaluate_transition(heuristic_policy, "B", "C", episodes=CFG.EVAL_EPS)

for m in ("heuristic", "finetune", "continual"):
    r = R[m]
    log(f"{m}: kappa_pre={r['kappa_pre']:.3f} kappa_recovery={r['kappa_recovery']:.3f} "
        f"(ratio={r['kappa_recovery']/max(r['kappa_pre'],1e-9):.2f}x)  t_rec={r['t_rec']} dip={r['dip_depth']:.3f}")

json.dump(R, open(os.path.join(os.path.dirname(__file__), "..", "documents", "figures", "results_mobility.json"), "w"),
           default=float, indent=1)
log("done")
