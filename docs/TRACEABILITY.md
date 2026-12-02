# Chat → implementation traceability

Source: `docs/source/FRONOMY_CHAT.md` (verbatim export). Status: **Done** (implemented and tested), **Changed** (implemented differently, reason given), **Not supported** (tested; the claim did not hold), **Not done**.

| Chat item | Status | Where / evidence |
|---|---|---|
| Nobel 2026: Hall & Woodford ("microeconomic foundations of macroeconomic stabilisation") | Verified against nobelprize.org / riksbank.se | README |
| Environment: 100 drones, 5 km², 4 hubs × 5 pads, heterogeneous battery 15–100 % | Done | `sim/gym_env.py` (chat interface, defects fixed); `sim/env.py` (physical benchmark) |
| Starter code defects (per-axis clip, no dt, global RNG, repeated crash penalty, un-limited accel) | Fixed | tests in `tests/test_theory_gym.py` |
| Forward-guidance price curve, 10-step horizon | Done | `coord/pricing.py`, guidance messages |
| Commitment penalty `λ₂‖π − π̂‖²` | Done, enforced as inertia + locks | RESULTS §4 |
| Hall dual regime, `b_crit` | Done (0.20; chat text says 15 %) | `coordinator.regime` |
| Deferred debt for hand-to-mouth drones | Done | ledger `debt_open/settle` |
| Attack 1: BMS attestation + energy audit, 10× slash | Done; plus energy-model check | RESULTS §5 |
| Attack 2: escrow, burn on no-show | Done | tests |
| Attack 3: CBF shield | Changed → velocity-filter approximation, no guarantee | RESULTS §2 |
| Attack 4: Merkle-signed guidance, equivocation rebate | Done (HMAC, not asymmetric) | tests |
| "Standard MARL baseline" (rush nearest charger <30 %) | Done as a **scripted** stand-in (`naive_local_rush`); no learned MARL | RESULTS §1 |
| Price signals stagger drones and prevent bank-run queues | **Not supported** — explicit slots do this; price elasticity lowered throughput | RESULTS §3 |
| "+20–30 % fleet utilisation" | **Not supported** — vs shortest-queue: no throughput gain (−0.06 ± 0.07 missions/drone-hr); vs naive rush: +0.76 ± 0.21 (+5 %) | RESULTS §1 |
| "25 % of battery hovering in queues" | Not measured; naive baseline hover energy not reported in RESULTS | — |
| "+30 % deliveries per drone" | **Not supported** (see utilisation) | RESULTS §1 |
| "20 % less battery-cycle degradation" | Not modelled | — |
| "Up to 80 % less cloud bandwidth" | Not measured (no onboard-policy/edge model) | — |
| Lyapunov + Nash proof vs 20 % greedy drones | **Not done** (empirical 20 % adversary test only) | MATH.md, RESULTS §5 |
| PPO/MARL training, Jetson/PX4 hardware-in-the-loop | Not done | ROADMAP |
| 1,000+ heterogeneous drones | Timing only (1,000 drones ≈ 10 s per 120 simulated s); not evaluated | — |
| Pricing product (behavioural bandit / commitment-constrained bandit, 90-day plan) | Not done (separate product) | — |
| Pricing: $50/drone/month + 2 % clearing fee; KCAA sandbox | Business assumptions, untested | GTM_AND_PILOT.md |
