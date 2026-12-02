# Architecture

```
operators ──signed HTTP──▶ Coordinator ──▶ signed, hash-chained forward guidance (slots + prices + Merkle root)
 drones  (telemetry, reserve,   │  ├─ scheduler: greedy multi-server projection per hub, depart-time shaping, deferral
 pads     arrived, started,     │  ├─ pricing: congestion price + commitment filter (inertia, locks, shock override)
 (meter)  done, pad_report)     │  ├─ regimes: attested ≤ b_crit → hand-to-mouth tier (priority, premium, compensated bumps)
                                │  ├─ ledger: escrow / tolls / deferred debt / slashing / rebates (conserved-total invariant)
                                │  ├─ defences: attestation, plausibility, energy-model check, pad energy audit
                                │  └─ audit log: append-only SHA-256 chain; reservations + ledger are replayed on recovery
```
- `fronomy/sim` — seeded simulator (`ChargingHubEnv`), deterministic baselines, the chat's `SwarmEconEnv` (RL interface), shield, adversaries, pad energy meter.
- `fronomy/coord` — coordinator, security, ledger, pricing, audit log, HTTP server, simulator adapter (drives the simulator **through the signed API**), dashboard.
- `fronomy/theory` — the chat's loss and reward as tested functions.
- `scripts/` — experiments, analysis, dashboard builder. `results/` — raw CSVs. `docs/RESULTS.md` — generated report.

Design decisions that differ from the chat (with evidence): explicit slot reservations carry load balancing (price elasticity off by default, RESULTS §3); an energy-model consistency check was added (RESULTS §5); admission control (deferral) is present but did **not** fix overload (RESULTS §6).

Advisory only: the coordinator never commands an aircraft; hard safety constraints must live outside it.
