from dataclasses import dataclass, field
from .pricing import PriceConfig


@dataclass(frozen=True)
class CoordConfig:
    """All physical values are placeholders until calibrated on operator telemetry."""
    pads_per_hub: int = 5
    charge_rate_per_s: float = 1 / 480
    charge_target: float = 0.90
    v_cruise: float = 15.0
    drain_cruise_per_s: float = 1 / 2400
    hard_reserve: float = 0.05
    safety_pad: float = 0.03
    emergency_batt: float = 0.08
    trigger_margin: float = 0.20
    # admission control (fixes Phase-1 finding #3)
    max_projected_wait_s: float = 600.0
    defer_retry_s: float = 120.0
    min_slack_for_defer_s: float = 180.0
    # guidance (forward-guidance curve)
    slot_s: float = 60.0
    horizon_slots: int = 15
    # commitments
    deviation_tolerance_s: float = 60.0
    noshow_grace_s: float = 120.0
    # security
    max_skew_s: float = 30.0
    stale_s: float = 30.0
    max_drain_factor: float = 1.5       # battery cannot fall faster than this x cruise drain (physical max ~1.43x in the sim model)
    max_speed_factor: float = 1.6       # position jump limit vs v_cruise
    strikes_untrusted: int = 3
    max_active_res_per_operator: int = 40
    reserve_bucket: tuple = (3, 1 / 20)         # capacity, refill per second (per drone)
    telemetry_bucket: tuple = (400, 150.0)      # capacity, refill per second (per operator)
    mode: str = "live"                  # "live" | "shadow"
    # Hall regimes and economy (chat s.2.B, s.3)
    b_crit: float = 0.20                # attested battery <= b_crit => hand-to-mouth regime
    capacity_kwh: float = 0.15          # must match the pad meter's pack size assumption
    phi_smooth: float = 0.0             # smoother price elasticity in hub choice. Default 0: the sweep in docs/RESULTS.md shows elasticity HURTS here
    w_time: float = 1.0                 # tokens per minute of waiting, used in the smoother's cost
    initial_balance: float = 1e6
    require_attestation: bool = True    # privileges (priority/emergency) need BMS-attested battery readings
    energy_check: bool = True           # dead-reckoning: claims must be consistent with the energy model since last charge
    energy_margin: float = 0.02
    model_drain_factor: float = 1.15    # scheduling estimate for a drone whose claim failed the check (conservative vs 1.0x)
    audit: bool = True                  # pad energy audit with slashing
    price: PriceConfig = field(default_factory=PriceConfig)
