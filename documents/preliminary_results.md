# Preliminary results (Nov 15, one seed) — shown at the Nov 17 progress presentation

Setup: train 60 iterations on A, then 40 on B, then 40 on C; test the final greedy policy for 4 episodes on A, B, C and the unseen D. Fine-tuning and retrain-from-scratch reuse the phase-A weights of the λ = 50 continual run; the λ = 5 run trained its own phase A.

## Final policy (after A → B → C), on-time delivery ratio
| Method | A | B | C | D (unseen) | C, 50% neighbor info lost |
|---|---|---|---|---|---|
| Static / reactive | 0.63 | 0.51 | 0.55 | 0.35 | 0.58 |
| Retrain from scratch | 0.77 | 0.76 | 0.59 | 0.49 | – |
| Naive fine-tuning | 0.95 | 0.92 | 0.95 | 0.45 | 0.94 |
| Continual, strong (λ = 50, β = 2) | 0.21 | 0.36 | 0.62 | 0.15 | 0.62 |
| Continual, tuned (λ = 5, β = 0.5) | 0.88 | 0.74 | 0.83 | 0.61 | 0.81 |

| Method | Iters to 90% after B / C | Avg forgetting (A, B) | Delay on C (slots) | Energy / packet on C |
|---|---|---|---|---|
| Static / reactive | – | 0 | 2.93 | 2.99 |
| Retrain from scratch | 30 / 26 | 0.15 | 1.72 | 2.87 |
| Naive fine-tuning | 0 / 14 | 0.00 | 1.66 | 1.80 |
| Continual, strong | 0 / 0 | 0.63 | 1.01 | 3.33 |
| Continual, tuned | 10 / 21 | 0.17 | 2.49 | 1.99 |

Change detector alarms: iteration 60 (true change 60) and 102–103 (true change 100).

## Findings
- Every learned policy beats the static rules on C; retraining from scratch needs 26–30 iterations to recover.
- Strong EWC/replay froze the policy (could not learn C, old skills degraded); weaker settings fixed most of this and gave the best result on unseen D.
- **Naive fine-tuning barely forgot → conditions A–C don't conflict.** The setup cannot yet show the benefit of continual learning.

## Limitations
- One seed; reruns with the same seed varied a lot (TensorFlow nondeterminism), so numbers are not reliable yet.
- Short training (40–60 iterations per condition).
- Baselines and the tuned run don't share the same phase A.
- Simplified model: fluid packets, closed-form bandwidth split, no collision avoidance, hand-tuned baseline.
- Recovery measured in training iterations, not in slots within a mission.
- The communication-constrained case was only an evaluation-time test (50% neighbor info dropped) on C.

## Figures
`prelim_code/fig_adaptation.png` (training curves across changes), `prelim_code/fig_retention_notitle.png` (final policy on A–D; used on the slides).
