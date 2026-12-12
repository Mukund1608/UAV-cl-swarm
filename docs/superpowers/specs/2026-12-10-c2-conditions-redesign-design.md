# C2 — Redesigning conditions A–D so they genuinely conflict (full design)

## Intent / why
Preliminary results (Nov 15, `docs/preliminary_results.md`) show naive fine-tuning scoring
0.95 / 0.92 / 0.95 on A / B / C after training on all three in sequence — it forgot almost
nothing. Until a policy optimized for a later condition does clearly worse on an earlier one,
the project can't demonstrate its central claim (continual learning beats naive fine-tuning).
This task redesigns B and C (and checks D) so that is no longer true, without touching the
MAPPO/EWC/replay/CUSUM mechanism itself (that's out of scope here).

## Root cause (why today's B/C don't conflict)
Each UAV's observation already contains per-channel jam level at itself and at the BS, and
an alive flag per neighbor; the relay mask hard-blocks dead UAVs. So B (jamming) and C
(relay failure) are both **fully legible from the current-step observation** — the policy
doesn't need to remember anything learned on A to react correctly to B or C; it just reads
the input and branches (hop channel if jammed, skip a masked neighbor). Channel-hopping and
mask-forced rerouting are cheap, instantaneous, and directly inferable, so A/B/C are really
one task with extra reactive branches, not three competing tasks — nothing forces the shared
weights to trade off.

Real catastrophic forgetting needs the same observable state to require **opposite optimal
actions** depending on which condition was last trained, in a way the per-step observation
can't already resolve.

## Goals
- A quantifiable forgetting gap: naive fine-tuning's PDR on A and/or B should drop
  meaningfully (target: ≥15–20 percentage points) after training through C, while continual
  (EWC+replay+CUSUM) retains most of it. This is the number the whole report's central claim
  rests on.
- Keep the change to `env.py`'s condition definitions only (jammer placement/shape, which
  UAVs fail) — no new observation features, no change to reward weights or the action space.
- Stay explainable in the interview: the conflict must map to a believable physical story,
  not an arbitrary numeric trick.

## Non-goals
- Not redesigning the observation space to make conditions partially observable from scratch
  (that's Option A below — rejected for time cost, see Approaches).
- Not changing D's overall shape unless validation shows it's no longer the hardest condition
  (see Open item below).

## Anti-goals
- A jammer so strong nothing gets delivered (floor effect — no comparison signal).
- Numbers that still show near-zero forgetting (same bug, wasted a cycle).
- A design only defensible by "we tuned it until the plot looked right," rather than a
  mechanism both of you can explain unprompted in the interview.

## Constraints
- Two CPU cores; keep iteration budgets close to today's (A:60, B:40, C:40) unless
  validation shows the harder conditions need more.
- A stays truly nominal (no jammer, all UAVs alive) — the clean baseline.
- D stays the unseen condition, evaluated but never trained on.

## Topology context (why this mechanism works)
`FORMATION` gives two natural relay chains from sensors to the BS at (0,500):
- **North chain:** UAV0 (750,300, near the north sensor cluster) → UAV2 (500,400) → UAV4
  (250,450) → BS
- **South chain:** UAV1 (750,700, near the south sensor cluster) → UAV3 (500,600) → UAV5
  (250,550) → BS

Each UAV's observation gives it *its own* per-channel jam reading and the BS's, but **not**
another UAV's local jam reading — only that neighbor's position, alive flag, and link
strength. A UAV deciding which neighbor to relay through therefore cannot directly observe
whether that neighbor's receive side is jammed; it can only infer it indirectly (e.g. the
neighbor's queue backlog growing) or rely on a learned prior. This existing partial
observability (already described in `docs/task1_system_model.md` §3: "UAVs observe only
local effects... → POMDP") is what Option B exploits, with no change to the observation
space.

## Approaches considered

**Option A — Partial observability redesign.** Strip/coarsen the direct per-channel jam
signal so regimes aren't always inferable per step, forcing a learned prior that must differ
by condition. Most rigorous/textbook-correct, but touches `env.py`'s observation construction
and needs the most validation. Rejected for now given the Dec 13 deadline; revisit only if B
(below) doesn't produce a usable gap.

**Option B — Spatial/topological trap (chosen).** Described below.

**Option C — Conflicting action on one axis.** Make transmit power's optimal value flip
between conditions (e.g. low power preferred near B's jammer, high power required in C's
sparser topology). Cheapest to implement and easiest to isolate in analysis, but a narrower,
more obviously "designed" conflict. **Kept in reserve**, layered on top of B only if a smoke
test shows B alone isn't enough (trigger condition below) — the two don't conflict with each
other.

## Chosen design (Option B)

### Condition B
- Move the jammer from (400, 500) to **UAV2's nominal slot, (500, 400)** — i.e. place it at
  the north chain's chokepoint receiver rather than a diffuse map coordinate.
- Make it **broadband**: jam all 4 channels, not just {0, 1}.
- Keep the existing jam power level (17 dB linear ratio) as the starting point — proximity to
  the receiver already dominates the link budget at this range (back-of-envelope: at ~30 m
  jitter from UAV2, `gain_lin` puts the jam term roughly two orders of magnitude above noise,
  before even raising power), so a power *increase* likely isn't needed. This is a numeric
  check, not a training run — first implementation step, before wiring it in.

**Effect:** `self.jam[r, c]` is indexed by *receiver*, so a jammer co-located with UAV2 blocks
anyone trying to relay **into** UAV2, on every channel — but does not affect UAV2's own
outgoing hop to UAV4 (that hop's receiver is UAV4, elsewhere). So UAV2 itself keeps working;
what breaks is specifically "can I route traffic to UAV2." UAV0's upstream traffic must
reroute to UAV1/UAV3 (south chain) instead — a **relay-selection** decision, not a channel
decision, and one UAV0 can't resolve by reading its own jam sensor (it isn't the one being
jammed). This is the actual conflict-producing mechanism, not raw jammer strength.

### Condition C
Open decision, flagged for you: fail **UAV3 (500, 600)** — the south chain's middle relay,
i.e. the one the swarm now depends on because of B's detour. With B's workaround removed,
south-origin traffic (from UAV1) has to cross over through UAV2 again — the same physical
slot that was "untrustworthy" in B is now necessary in C. That's the direct contradiction: a
fine-tuned policy carries forward "avoid routing through (500,400)" from B into C, where doing
so is actively costly.

This is a **single failure**, down from today's two (UAV1 and UAV4). I chose one over two to
keep the mechanism surgical and legible — adding a second, unrelated failure (e.g. UAV4) would
also cripple the north chain's own exit and muddy whether a score drop comes from this
mechanism or just "more things are broken." If you'd rather keep two failures for difficulty
parity with today's design, the second one should be chosen to *not* interfere with the
north-chain exit (UAV2→UAV4→BS) — that's the one open call I'd like your read on before
implementing.

### D (unseen) — not changed, flagged for re-check
D's mobile jammer circles roughly (450, 500) and fails UAV0. It already sits near the new
chokepoint region, so it's plausibly still the hardest condition. Left untouched for this
task; if the validation run (below) shows D scoring suspiciously close to or above B/C, we
revisit it as a follow-up rather than block C2 on it.

## Validation plan (before trusting any full training run)
1. Numeric check only (no training): with the jammer at (500,400), broadband, current power,
   confirm via the existing `gain_lin`/SINR formulas that no (channel, power-level) choice
   lets a hop *into* UAV2 clear `GAMMA_TH` — i.e. the escape really is closed on the cheap
   axes. Adjust jam power only if this check fails.
2. Smoke test: 1 seed, reduced iteration budget, just the naive-fine-tuning branch (A→B→C,
   eval on A/B/C/D). **Trigger for Option C fallback:** if fine-tuning's PDR on A or B drops
   less than ~15 points after training through C, layer in Option C's power-axis conflict
   before committing to full 5-seed runs.
3. Only once (1) and (2) look right: full 5-seed runs (that's C4, not this task).

## What's left to the builder (me, at implementation time)
- The exact jam-power numeric check in step 1 above.
- Condition C's second failure (if you want to keep two) — your call, flagged above.
- Any ITERS budget increase if the smoke test shows B/C need more iterations to converge than
  today's 40 each.

## Branch
`conditions`, per TASKS.md. Depends on C1 landing first (same config-driven `src/env.py`).
