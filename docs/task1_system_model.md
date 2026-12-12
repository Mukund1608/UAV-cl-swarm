# Task 1 – System Model and Resilience Formulation (as submitted in Homework)

> Note for the final report: parts of this differ from `prelim_code/env.py` (movement options, channel model, fluid packets, bandwidth price). See the mismatch list in CLAUDE.md. The final report must describe what the code does.

## 1. Network, entities, resources
Disaster scenario: UAVs collect traffic from ground sensors and forward it (possibly multi-hop) to one ground base station (BS). Time slots t = 1…T of length τ.

- **UAVs** 𝒰 = {1,…,N}, N = 6, fixed altitude H = 100 m, 2-D position qᵢ(t) in an L×L area (1 km × 1 km)
- **Ground sensors** 𝒦 = {1,…,K}, K = 20, positions w_k, Poisson traffic rate λ_k, deadline D_max
- **Base station** at q_BS (the gateway / sink)
- **Adversary / faults:** jammer at q_J(t) with power P_J on channel set 𝒞_J(t); UAV availability aᵢ(t) ∈ {0,1} (0 = failed relay)
- **Links:** access (sensor → UAV), U2U relay (UAV → UAV), backhaul (UAV → BS)
- **Resources:** M orthogonal channels of bandwidth B; discrete power levels {P₁,P₂,P₃} ≤ P_max; battery Eᵢ(t); buffer Q_max
- **Condition sequence** e(t) ∈ {A, B, C, D}: A nominal; B static jammer; C relay failure; D (unseen) mobile channel-sweeping jammer + failure

## 2. Channel, mobility, energy
- SINR: γᵢⱼ(t) = pᵢ gᵢⱼ / (σ² + Σ_{same channel} p_k g_kj + 𝟙{c ∈ 𝒞_J} P_J g_Jj)
- Rate: Rᵢⱼ(t) = B log₂(1 + γᵢⱼ(t)); link usable only if γᵢⱼ ≥ γ_th
- Mobility: qᵢ(t+1) = qᵢ(t) + v_max τ u(mᵢ(t)), u = compass direction or hover
- Energy per slot: eᵢ(t) = (P_hov + κ‖vᵢ‖²)τ + pᵢ(t)τ; Eᵢ(t+1) = Eᵢ(t) − eᵢ(t)
- Queue: Qᵢ(t+1) = max(Qᵢ − Rᵢ,ᵣᵢ τ/ℓ, 0) + Aᵢ(t) + Σ_{j: rⱼ = i} Sⱼ(t)

## 3. Decision variables (per UAV, per slot)
- mᵢ(t): movement (physical action)
- rᵢ(t) ∈ {BS} ∪ 𝒰\{i}: next-hop relay (network)
- cᵢ(t) ∈ {1…M}: channel (network)
- pᵢ(t) ∈ {P₁,P₂,P₃}: transmit power (network)
User association: each sensor attaches to the strongest available UAV (not learned).

State S(t): positions, batteries, queues, availability, per-channel link SINRs, sensor positions/rates, jammer position/channels, condition e(t). UAVs observe only local effects (interference, missing neighbors) → POMDP.

## 4. Objective
maximize E[ Σₜ ( w₁Φ(t) − w₂D̄(t) − w₃Ē(t) − w₄Ψ(t) ) ]
- Φ(t): on-time delivered / generated packets
- D̄(t): mean end-to-end delay / D_max
- Ē(t): mean UAV energy / e_max
- Ψ(t): fraction of active links within margin Δ of outage (disruption risk)

Weighted sum → directly the RL reward. Ψ makes it a resilience objective rather than pure throughput.

## 5. Constraints
- C1 positions in area; C2 speed limit; C3 collision avoidance (min separation)
- C4 battery reserve Eᵢ ≥ E_min; C5 power cap
- C6 relay only to a neighbor with γ ≥ γ_th and aⱼ = 1 (relay failure enters here)
- C7 one transmitter per channel per receiver; C8 loop-free routes within h_max hops
- C9 finite buffers and deadlines; C10 sensors stay covered (soft)
Implementation: C1–C3, C5, C6 by action masking; C4, C9, C10 by reward penalties.

## 6. How motion changes communication
Distance changes path loss and SINR; elevation changes LoS probability; distance to the jammer changes jamming power; positions define the neighbor set, so motion decides which relay choices exist at all.

## 7. Main tradeoff
Mobility vs communication: communication actions (channel, power, reroute) act instantly and cheaply but are capped; physical repositioning fixes what they can't but costs ~100× more energy, takes several slots, and can break coverage. Secondary: coverage vs connectivity; efficiency vs robustness (single best relay = single point of failure). Problem is mixed-integer, non-convex, decentralized and non-stationary → motivates continual MARL.
