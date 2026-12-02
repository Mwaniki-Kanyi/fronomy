# Fronomy — an "Economic Flight Controller" for drone-swarm charging and airspace coordination

A research prototype that applies the 2026 Nobel-recognised ideas of **Robert E. Hall** (hand-to-mouth vs. forward-looking agents) and **Michael Woodford** (credible forward guidance / commitment) to drone fleets: a coordinator publishes **binding forward guidance** (pad slots and prices), drones in two **liquidity regimes** react to it, and a token ledger with escrow, audit and slashing makes false claims costly.

> The 2026 Prize in Economic Sciences went to Hall and Woodford "for microeconomic foundations of macroeconomic stabilisation" (Royal Swedish Academy of Sciences, verified on nobelprize.org / riksbank.se). This project is **not affiliated with or endorsed by** the Nobel Foundation, the Academy or the laureates. It adapts their ideas by analogy; it does not reproduce their models.

**Status: simulator-backed research prototype. Not flight software, not a safety system, not certified.** All physics are uncalibrated placeholders. The design is advisory: the coordinator never commands an aircraft.

The idea originated in a long exploratory chat, preserved verbatim in [`docs/source/FRONOMY_CHAT.md`](docs/source/FRONOMY_CHAT.md). [`docs/TRACEABILITY.md`](docs/TRACEABILITY.md) says, claim by claim, what was built, changed, or **not supported by the evidence**.

## Headline results (20 seeds, 100 drones, 20 pads — full tables in [`docs/RESULTS.md`](docs/RESULTS.md))
| | Missions/drone-hr | p95 pad wait | Energy failures | Close-pass pair-steps/hr |
|---|---|---|---|---|
| naive "rush the nearest charger" | 14.21 ± 0.26 | 405 s | 3.35 ± 1.48 | 547 |
| shortest-queue (strong simple baseline) | 15.03 ± 0.14 | 174 s | 0.05 ± 0.10 | 31 |
| **Fronomy coordinator (signed API)** | 14.97 ± 0.14 | **29 s** | **0.00** | **16** |

- Large, repeatable wins in **waiting time, queues and close passes**; a ≈ 5 % throughput gain over the naive baseline.
- **No throughput gain over a good simple baseline.** The chat's "+20–30 % utilisation / +30 % deliveries / −25 % hover" claims are **not supported**.
- Using the price curve to steer hub choice **hurt** performance; explicit slot reservations do the load balancing. Prices are for settlement and incentives.
- **Overload** (140 drones on 20 pads): higher throughput (+0.49 ± 0.09) but **more energy failures** than shortest-queue (+5.1 ± 1.7). Size the pads; the scheduler does not fix under-provisioning.
- **Battery-spoofing adversaries** (20 % of drones): lying never paid for the liar, but undetected small lies still degrade service. Defences catch large lies; stealth lies remain open (see [`docs/SECURITY.md`](docs/SECURITY.md)).
- The Lyapunov/Nash stability proof proposed in the chat is **not** provided.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[analysis]"          # numpy only is needed for the library; analysis extras for scripts
python -m unittest discover -s tests -t . -v          # 76 tests
python -m fronomy.coord.server --port 8080 --mode shadow   # HTTP API + live console at http://localhost:8080
python scripts/run_experiments.py main 0 10           # ≈ 3 min per 10 seeds on one CPU; see scripts/ for all experiments
python scripts/analyze.py                             # regenerates docs/RESULTS.md from results/*.csv
```

## Layout
`fronomy/sim` simulator, baselines, RL environment `SwarmEconEnv` · `fronomy/coord` coordinator, security, ledger, pricing, HTTP server, dashboard · `fronomy/theory` the chat's loss/reward as code · `scripts/` experiments · `results/` raw CSVs · `docs/` architecture, math, security, traceability, GTM notes.

## Known limitations
Demo keys/HMAC only; no TLS or hardware attestation; the shield is **not** a collision-avoidance guarantee; replay counters and the price curve are not persisted across restart; no learned (MARL/PPO) baseline; no hardware-in-the-loop; no calibration to real telemetry; 2-D kinematics only. Details in [`docs/SECURITY.md`](docs/SECURITY.md).

## Roadmap
1. Calibrate with operator telemetry (shadow mode). 2. Asymmetric signatures and device-key provisioning. 3. Learned-policy baselines (PPO/MARL) on `SwarmEconEnv`. 4. Formal analysis of the commitment mechanism. 5. Hardware-in-the-loop (PX4/ArduPilot). 6. Regulator engagement with a safety case.

## License
MIT — see [`LICENSE`](LICENSE). Replace the copyright holder with your own name before publishing.
