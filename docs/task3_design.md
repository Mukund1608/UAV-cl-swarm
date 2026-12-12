# Task 3 – Multi-Agent and Continual-Learning Design

## Decision problem
A decentralized POMDP / Markov game: each UAV is an agent with a local observation; all share a team reward (the Task 1 objective).

**Observation oᵢ (51 numbers in code):** own position, battery, queue, alive flag; jamming level per channel at itself and at the BS; for each other UAV: relative position, alive flag, link strength, queue; one-hot UAV id; link strength to BS; current bandwidth price μ.

**Action aᵢ = (move, relay, channel, power):** 5 moves × (BS or another UAV) × 4 channels × 3 power levels. Invalid relays (self, failed UAVs) are masked.

**Reward (per slot, shared):** 1.0·delivery − 0.2·delay − 0.1·energy − 0.2·risk.

**Coordination:** parameter sharing (one actor) + centralized critic during training + the bandwidth price μ broadcast by the BS (from Homework 3(a): the shared BS bandwidth is split by a congestion price; UAVs observe μ).

## Learning architecture (MAPPO, centralized training / decentralized execution)
- Shared actor πθ: 2 × 128 tanh, four action heads
- Central critic V(s): 2 × 256 tanh over all six observations concatenated (training only)
- 8 parallel episodes × 80 slots per iteration; GAE (γ = 0.95, λ = 0.95); 4 PPO epochs, clip 0.2, entropy 0.01; actor lr 3e-4, critic 1e-3

## Continual-learning components
1. **CUSUM change detector** on a disruption score = mean observed jamming + 3 × fraction of failed UAVs (k = 0.15, h = 0.6). An alarm triggers consolidation of the policy from just before the change. It reacts; it does not predict.
2. **EWC:** L_EWC = (λ/2) Σⱼ Fⱼ(θⱼ − θⱼ*)², Fisher from 512 stored observations; penalty additionally divided by 1e4 in code (λ is quoted on that scale).
3. **Replay:** up to 1,000 observations + old policy logits stored per consolidation (cap 4,000); each update adds β·KL(π_old ‖ πθ) on 256 samples.

Training loss after a change: L(θ) = L_PPO(θ) + L_EWC + β·KL(π_old ‖ πθ)

## How knowledge is shared / forgetting reduced
- Parameter sharing: experience from any UAV updates the one policy, so any UAV can take over a failed relay's role.
- EWC protects weights important for past conditions; replay keeps behavior on past observations unchanged.
- Two timescales: the price μ adapts bandwidth every slot (no retraining); the detector + EWC/replay handle lasting changes.

## Baselines (same code, components switched off)
| Method | Start | EWC | Replay | Detector |
|---|---|---|---|---|
| Static / reactive | hand rules (`heuristic_policy`) | – | – | – |
| Retrain from scratch | new network per condition | off | off | off |
| Naive fine-tuning | previous weights | off | off | off |
| Continual MAPPO | previous weights | on | on | on |

Ablations still to run: no EWC, no replay, IPPO (MAPPO without the central critic).
