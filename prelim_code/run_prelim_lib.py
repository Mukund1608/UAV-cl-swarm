"""Shared helper: run only the continual branch (A->B->C) with given EWC lambda / replay beta."""
import time
from mappo import ContinualMAPPO
ITERS = {"A": 60, "B": 40, "C": 40}


def run_continual(lam, beta, seed=0, eval_eps=4):
    t0 = time.time()
    ag = ContinualMAPPO(seed=seed, ewc=True, replay=True, detect=True, ewc_lambda=lam, replay_beta=beta)
    curve, matrix, it = [], {}, 0
    for cond in ["A", "B", "C"]:
        for k in range(ITERS[cond]):
            B, s = ag.rollout(cond, seed=seed * 10000 + it)
            if ag.check_change(s["detect_stat"], it):
                ag.consolidate(steps_back=1)
            ag.update(B)
            curve.append(dict(it=it, cond=cond, pdr=float(s["pdr"])))
            it += 1
        matrix[cond] = {c: ag.evaluate(c, eval_eps) for c in "ABCD"}
        print(f"[{time.time()-t0:5.0f}s] lam={lam} beta={beta} after {cond}:",
              {c: round(v['pdr'], 3) for c, v in matrix[cond].items()}, flush=True)
    return dict(curve=curve, matrix=matrix, detections=ag.detections, lam=lam, beta=beta,
                commdrop=ag.evaluate("C", eval_eps, comm_drop=0.5))
