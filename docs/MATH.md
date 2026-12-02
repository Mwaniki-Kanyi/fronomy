# Formulation (from the source chat, §"Mathematical Formulation") — what is implemented, and what is *not* proved

Source: `docs/source/FRONOMY_CHAT.md`. The chat's LaTeX lost its +/- signs in export; signs below follow the surrounding text.

## Coordinator loss (Woodford-style)
`L = Σ_k β^k [ ‖x_k − x*‖² + λ₁‖Δu_k‖² + λ₂‖π_k − π̂_{k|k−1}‖² ]`
- `x` hub/sector utilisation, `x*` target; `Δu` swarm command volatility; `π` realised toll; `π̂` the promised toll.
- Implemented as `fronomy.theory.coordinator_loss` and, per step, inside `SwarmEconEnv` (`congestion_loss + 2.5 · commitment_violation`).
- In the production coordinator the commitment term is **enforced**, not only penalised: a promised slot price moves by at most `max_step` per refresh and not at all once a reservation locks it, except under a declared structural shock (pad fault) — `fronomy.coord.pricing.ForwardCurve`.
  Measured effect (RESULTS §4): inertia cuts the summed squared revision from 365 to 35 (max_step 0.25) and 1.5 (max_step 0.05) with no measurable throughput cost.

## Drone reward (Hall-style regimes)
`r = v_task − κ‖a‖² − φ(b)·π − Ψ_col(d)`, `φ(b) = φ_smooth if b > b_crit else 0` (hand-to-mouth drones ignore the toll; the toll accrues as deferred debt).
- Implemented as `fronomy.theory.drone_reward`. The chat leaves `Ψ_col` open; we use `(1/d − 1/d_safe)²` inside `d_safe`.
- **Discrepancy in the source:** the chat's table says "<15 % battery", while its code and formulas use `b_crit = 0.20`. We use 0.20 (configurable).
- In the coordinator, a drone is hand-to-mouth only if its reading is *attested* and `≤ b_crit`; such drones are inserted ahead of ordinary reservations at a 1.5× premium, and delayed drones are compensated (`h2m_priority`).

## What is NOT established
The chat proposes proving "Lyapunov stability + Nash equilibrium bounds" against 20 % greedy drones. **No such proof is provided here.** What exists is empirical:
a 20 % spoofing-adversary experiment (RESULTS §5) and the commitment/elasticity ablations (§3–4). The formal result remains open research, and the price-as-load-balancer premise was **not** supported by our simulations (RESULTS §3).
