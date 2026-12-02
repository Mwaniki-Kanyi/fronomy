# Threat model and defences

Maps the chat's four attacks to what is implemented, how it was tested, and what is left open.

| Chat attack | Defence implemented | Evidence | Residual risk |
|---|---|---|---|
| 1. Hand-to-mouth battery spoofing | (a) BMS-style attestation binds the value to a device key; (b) per-sample plausibility; (c) **dead-reckoning energy-model check** (not in the chat) with model-estimate scheduling and demotion; (d) pad-side energy audit, fine = 10× the session toll | unit tests; RESULTS §5 | A fully compromised BMS can sign any value. Lies inside the detection band (≈ ≤0.06 of battery in our model) are undetectable and still cause priority bumps (griefing). Thresholds assume a calibrated drain model. |
| 2. Sybil / congestion spoofing | Escrow = 50 % of expected toll per reservation; no-show burns it; per-operator quota; per-drone rate limit | unit tests | The escrow ratio and quotas are untuned; no weather/emergency excuse path exists. |
| 3. Adversarial oscillation | Pairwise control-barrier-style velocity filter with bounded braking (`Config.shield`) | RESULTS §2: ≈10× fewer close passes | **Not a safety guarantee.** Braking is acceleration-limited; min separation still reaches ~1–3 m in simulation. Real aircraft need certified onboard detect-and-avoid. |
| 4. Coordinator equivocation | Hash-chained, HMAC-signed guidance with Merkle root; two validly signed messages with the same version and different content earn the claimant a rebate | unit tests | HMAC is symmetric: anyone holding the key could forge both messages. Needs asymmetric signatures. |

## Platform-level gaps (read before any real use)
- Demo keys only; no TLS, rotation, revocation workflow or hardware secure element.
- Replay-protection counters are not persisted across a restart (timestamp skew limits the window to ±30 s).
- Telemetry and the promised price curve are not recovered after restart (drones re-send; curve re-bases).
- Untrusted status is permanent in the MVP; there is no appeal/recovery path.
- No regulator interface, no remote-ID integration, no lost-link handling.

## Reporting vulnerabilities
Please open a private security advisory on the repository rather than a public issue.
