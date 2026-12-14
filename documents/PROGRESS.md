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

**4. Full experiment runs** — *done*
Ran every method (hand-coded rules, retrain from scratch, plain fine-tuning, our
continual-learning method) 3 times each, across all test scenarios including one never
seen before, plus a version where drones can't always hear each other.
Hit a real bug along the way: the first run showed our method forgetting *more* than
plain fine-tuning — backwards. Traced it to the change-detector's timing: it protects a
snapshot taken a few steps after a disruption starts, not cleanly before it, so it was
anchoring to an already-half-corrupted state. Fixed how far back it looks, re-ran, and
now our method forgets less than plain fine-tuning on average (about 14 points of score
vs about 19, averaged over the 3 runs) — modest, not dramatic, but consistently in the
right direction, which is the result the whole project rests on.

**5. Ablations** — *done*
Ran stripped-down versions (replay only, EWC only) to see which piece is actually doing
the work. Hit the same kind of timing bug as task 4: a freshly-built ablation agent's
change detector started with no memory of what "normal" looked like, so for some runs it
never fired at all and both variants silently became plain fine-tuning (identical
results — a dead giveaway something was wrong). Fixed by carrying over the shared
agent's detector state when cloning it. Re-ran on 1 seed (time-constrained, labeled as
such): replay-only showed no forgetting at all, EWC-only still forgot about 6 points —
suggesting replay is doing more of the protective work than EWC in this setup.

**6. Plots** — *ready to start*
Turn the results from 4 into the charts the report needs.

**7. README**
Short instructions so anyone (including whoever grades it) can regenerate the figures
from the code.
