# Task 2 – Performance and Continual-Learning Metrics (as submitted in Homework)

Measurement setup: condition changes at known slots t_k. Each metric is computed over a sliding window of W slots (e.g. 50) in three phases: **before** [t_k − W, t_k), **during** [t_k, t_k + T_rec], **after** [t_k + T_rec, t_k + T_rec + W]. Report per method, per transition, mean over 5 seeds with 95% CI.

Implementation status in `prelim_code/`: ✅ implemented · ⚠️ partial · ❌ missing

| # | Metric | Definition | Status |
|---|---|---|---|
| M1 | On-time delivery ratio (PDR) | on-time delivered / generated over window W | ✅ |
| M2 | Delay + reliability | mean and 95th-percentile end-to-end delay; ρ = 1 − (outage link-slots / active link-slots) | ⚠️ mean delay only |
| M3 | Recovery | T_rec = first slot after t_k where PDR stays ≥ (1−ε)·PDR_pre for W_s slots (ε = 0.1); dip depth δ = PDR_pre − min PDR; resilience loss R_loss = Σ max(PDR_pre − PDR(t), 0) | ⚠️ only "iterations to reach 90%" during training, not within a mission |
| M4 | Continual-learning | matrix a_{k,j} = PDR of policy trained up to k, tested on j; forgetting F_j = max_{l<K} a_{l,j} − a_{K,j}; BWT = mean(a_{K,j} − a_{j,j}); FWT = mean(a_{j−1,j} − b_j) (b_j = untrained policy); zero-shot G_D = a_{C,D} / a*_D | ⚠️ forgetting + BWT only |
| M5 | Energy efficiency | η_E = total energy / on-time delivered packets; split propulsion vs transmit | ⚠️ total only |
| M6 | Communication overhead | O = control bits / (control + data bits) | ❌ |
| M7 | Disruption risk | mean Ψ(t) per phase | ✅ (in reward / info) |
| M8 | Mobility vs communication | κ_mob = non-hover moves / all decisions during recovery | ❌ |
| M9 | Prediction quality (only if prediction is used) | precision, recall, lead time of disruption warnings | ❌ (detector reacts, does not predict) |

Hypotheses: H1 continual adapts faster than retraining; H2 no forgetting (F ≈ 0, BWT ≥ 0) while fine-tuning forgets; H3 generalization (FWT > 0, best G_D); H4 cost within ~15% of baselines (η_E, O); H5 anticipation lowers dip depth (ablation).

Required by the assignment as a minimum: delivery, latency/reliability, adaptation/recovery time, one continual-learning metric, plus energy and inter-agent communication overhead, measured before/during/after each transition.
