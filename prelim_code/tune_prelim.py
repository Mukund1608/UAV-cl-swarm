"""Quick re-run of the continual branch with weaker EWC / replay weights (stability vs plasticity)."""
import json, sys
import run_prelim_lib as L
lam, beta = float(sys.argv[1]), float(sys.argv[2])
res = L.run_continual(lam, beta)
json.dump(res, open(f"results_continual_l{lam:g}_b{beta:g}.json", "w"), default=float, indent=1)
