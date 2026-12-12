# What each task is actually doing

Plain-language companion to TASKS.md — what each item means and why it matters.

**1. Config + requirements.txt**
One file (`config.py`) holding the settings that used to be buried in code — seed,
training length, which conditions to run. `requirements.txt` lists the exact Python
packages needed. Point of this: anyone can reproduce a run without hunting through code.

**2. Redesign conditions B and C** — *done*
The three test scenarios (jamming, drone failure) used to barely conflict with each
other, so our AI never had to forget anything when learning a new one — it just kept
getting better across all three. That meant we couldn't show our method (which protects
old skills while learning new ones) actually does anything useful.
Fix: changed *where* the jammer sits and *which* drones fail, so a trick the AI learns
in one scenario becomes the wrong move in another. Took two corrections to get right:
first the jammer was too strong and broke everything; then failing only one drone in
condition C left an easy detour that avoided the conflict entirely. With both fixed,
the test now shows a real, large forgetting effect (plain fine-tuning's score on the
jamming scenario drops 36 points after training on the failure scenario) — this is the
central result the whole project needs, and it's now confirmed working.

**3. Recovery time + communication overhead metrics**
Two measurements the assignment requires that we didn't have: how fast the swarm
recovers after something goes wrong, and how much of its communication is overhead
(coordination/control messages) versus actual data.

**4. Full experiment runs** — *ready to start*
Now that the conditions actually conflict, run every method (hand-coded rules, retrain from
scratch, plain fine-tuning, our continual-learning method) several times each, across all
test scenarios including one it's never seen before.

**5. Ablations** — *blocked on 2*
Run stripped-down versions of our method (remove just the memory-protection part, remove
just the replay part) to show which pieces are actually doing the work.

**6. Plots** — *blocked on 4*
Turn the results from 4 into the charts the report needs.

**7. README**
Short instructions so anyone (including whoever grades it) can regenerate the figures
from the code.
