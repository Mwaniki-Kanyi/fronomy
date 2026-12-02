# Go-to-market notes and pilot template

**Status: hypotheses from the source chat. None of the commercial figures below is supported by this repository's evidence.** Verify regulations with counsel and the regulator before relying on any of it.

## What the evidence currently supports saying
- Against a simple "rush the nearest charger" policy, the coordinator raised throughput ≈ 5 % and removed most energy failures and long queues in simulation.
- Against a good simple baseline (join the shortest queue) there is **no throughput gain**; the benefit is shorter, predictable waits, fewer close passes and auditable commitments.
- At fleet sizes above pad capacity the coordinator does not meet a safety non-inferiority gate (more energy failures than shortest-queue). Size the pads.

## Hypotheses carried from the chat (untested)
Per-drone subscription (chat: $50/drone/month) + clearing fee (chat: 2 % of reservations); first market Kenya/East Africa; regulator partnership.

## Pilot template (shadow mode first)
1. Data request to 1–3 operators: charge-queue logs, hover time, energy per mission, pad utilisation, near-miss reports.
2. Run `python -m fronomy.coord.server --mode shadow`; the operator posts telemetry and dispatch events, the coordinator only records what it would have recommended (`/v1/shadow/report`).
3. Calibrate drain/charge constants from telemetry; re-run the benchmark with calibrated values.
4. Only with written approval and a safety case: advisory mode on a low-risk route.
Exit criteria (pre-register before looking at data): energy failures and close-pass diagnostics not worse than the operator's current practice (upper CI bound), p95 pad wait ≥ 25 % lower, commitment slip within an agreed bound.

## Regulator sandbox one-pager (draft outline — not a legal document)
Purpose; scope (advisory scheduler, no aircraft control); data handled; safety case summary (hazard log, shadow-mode period, fallback to operator's own rules); metrics and reporting cadence; stop conditions; contacts. The legal basis, current KCAA instruments and sandbox route must be confirmed with the authority.
