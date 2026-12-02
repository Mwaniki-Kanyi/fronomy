from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    """Benchmark parameters. Every physical value is an uncalibrated placeholder
    (dossier s.10.1: 'battery drain and charge are dimensionless constants')."""

    # Fleet and sector (dossier s.8: 100 drones, 5 km square, 4 hubs x 5 pads)
    n_drones: int = 100
    pads_per_hub: int = 5
    area_m: float = 5000.0

    # Time (fix: the source had no dt; everything below is per second)
    dt: float = 1.0
    horizon_s: int = 7200

    # Kinematics (fix: vector-norm speed limit instead of per-axis clipping)
    v_cruise: float = 15.0      # m/s
    v_max: float = 20.0         # m/s, norm limit
    a_max: float = 3.0          # m/s^2, norm limit
    hub_radius: float = 50.0    # m, capture radius (source value)
    wp_radius: float = 30.0     # m, mission waypoint reached

    # Energy (fraction of full battery; placeholder calibration)
    drain_cruise_per_s: float = 1.0 / 2400.0   # ~40 min endurance, same while hovering
    drain_accel_coeff: float = 2e-5            # per (m/s^2)^2 per s
    charge_rate_per_s: float = 1.0 / 480.0     # 0 -> 100 % in 8 min
    charge_target: float = 0.90
    init_batt_low: float = 0.15
    init_batt_high: float = 1.00

    # Charging policy
    trigger_margin: float = 0.20    # request charge when batt <= E(to nearest hub) + margin
    fixed_trigger: float = 0.25     # source-style fixed threshold baseline
    hard_reserve: float = 0.05      # never plan to land with less than this
    emergency_batt: float = 0.08    # coordinator emergency-priority threshold

    b_crit: float = 0.20            # Hall 'hand-to-mouth' liquidity threshold (chat s.1)
    capacity_kwh: float = 0.15      # placeholder pack size; used only by the pad energy meter

    # Safety shield (control-barrier-style separation filter, chat s.3 attack 3)
    shield: bool = True
    shield_d_safe: float = 12.0     # m, barrier distance
    shield_d_act: float = 150.0     # m, pairs closer than this are filtered
    shield_alpha: float = 0.25      # 1/s, class-K gain: closing rate <= alpha * (d - d_safe)

    # Adversaries (chat s.3 attack 1: battery spoofing, 'hand-to-mouth' claims)
    liar_fraction: float = 0.0
    lie_rate_factor: float = 2.5    # reported battery falls this x faster (< coordinator's 3x plausibility bound)
    lie_max_bias: float = 0.35

    # Diagnostics
    conflict_dist: float = 10.0     # m; pair closer than this counts as a conflict
    wp_table_len: int = 400
