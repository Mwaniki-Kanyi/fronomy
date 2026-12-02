"""SwarmEconEnv: the chat's s.1 'Charging Hub Bottleneck' environment, same interface, defects fixed.

Interface preserved:  reset() -> obs ;  step(drone_accels, new_guidance_curve) -> (obs, drone_rewards,
coordinator_reward, n_crashes).  Observation layout preserved: [pos/5000 (2), battery, is_hand_to_mouth, flat guidance].

Fixes versus the chat's listing (each has a test):
  * explicit dt; velocity and acceleration limited by vector NORM (the listing clipped per axis, so diagonal speed
    could reach 28 m/s) and acceleration was applied as a raw per-step delta with no limit;
  * seeded RNG (the listing used global np.random);
  * crashed drones latch: they stop moving/draining and are penalised once (the listing re-charged -100 every step);
  * pad service is capacity-limited per hub as in the listing, but pads are only counted for drones inside the radius
    and below a landing speed, and charging is dt-scaled;
  * the guidance shape is validated.
Chat constants are kept as defaults (0.001 base drain, 0.0005 thrust coefficient, +0.05 charge). They are toy values:
use `fronomy.sim.ChargingHubEnv` for the physically scaled benchmark.
"""
import numpy as np


class SwarmEconEnv:
    def __init__(self, n_drones=100, n_hubs=4, pads_per_hub=5, horizon=10, dt=1.0, seed=None,
                 base_drain=0.001, accel_drain=0.0005, charge_per_step=0.05, v_max=20.0, a_max=4.0,
                 hub_radius=50.0, landing_speed=1.0, b_crit=0.20, lam_commit=2.5, crash_penalty=100.0, thrust_cost=0.1):
        assert n_hubs == 4, "hub layout from the chat is fixed at 4 hubs"
        self.n, self.n_hubs, self.capacity, self.H, self.dt = n_drones, n_hubs, pads_per_hub, horizon, dt
        self.p = dict(base_drain=base_drain, accel_drain=accel_drain, charge=charge_per_step, v_max=v_max, a_max=a_max,
                      radius=hub_radius, land=landing_speed, b_crit=b_crit, lam=lam_commit, crash=crash_penalty,
                      thrust=thrust_cost)
        self.hubs = np.array([[1250, 1250], [3750, 1250], [1250, 3750], [3750, 3750]], dtype=float)
        self._seed = seed
        self.reset(seed)

    @property
    def obs_dim(self):
        return 4 + self.n_hubs * self.H

    def reset(self, seed=None):
        self.rng = np.random.default_rng(self._seed if seed is None else seed)
        self.pos = self.rng.uniform(0, 5000, size=(self.n, 2))
        self.vel = np.zeros((self.n, 2))
        self.battery = self.rng.uniform(0.15, 1.0, size=self.n)
        self.dead = np.zeros(self.n, bool)
        self.forward_prices = np.ones((self.n_hubs, self.H))
        self.committed_curve = self.forward_prices.copy()
        return self._get_obs()

    def _get_obs(self):
        h2m = (self.battery <= self.p["b_crit"]).astype(float)[:, None]
        g = np.broadcast_to(self.forward_prices.flatten(), (self.n, self.n_hubs * self.H))
        return np.hstack([self.pos / 5000.0, self.battery[:, None], h2m, g])

    def step(self, drone_accels, new_guidance_curve):
        p, dt = self.p, self.dt
        a = np.asarray(drone_accels, float)
        g = np.asarray(new_guidance_curve, float)
        if a.shape != (self.n, 2) or g.shape != (self.n_hubs, self.H):
            raise ValueError(f"expected accels {(self.n, 2)} and guidance {(self.n_hubs, self.H)}, got {a.shape}, {g.shape}")
        if not (np.isfinite(a).all() and np.isfinite(g).all()):
            raise ValueError("non-finite action")
        alive = ~self.dead
        an = np.linalg.norm(a, axis=1)
        a = a * np.minimum(1.0, p["a_max"] / np.maximum(an, 1e-9))[:, None]          # norm-limited accel
        a[~alive] = 0.0
        vel = self.vel + a * dt
        vn = np.linalg.norm(vel, axis=1)
        vel *= np.minimum(1.0, p["v_max"] / np.maximum(vn, 1e-9))[:, None]            # norm-limited speed
        vel[~alive] = 0.0
        self.vel = vel
        self.pos = np.clip(self.pos + self.vel * dt, 0, 5000)
        drain = (p["base_drain"] + p["accel_drain"] * np.sum(a ** 2, axis=1)) * dt
        drain[~alive] = 0.0
        self.battery = np.maximum(0.0, self.battery - drain)

        dists = np.linalg.norm(self.pos[:, None, :] - self.hubs[None], axis=2)
        speed = np.linalg.norm(self.vel, axis=1)
        at_hub = (dists < p["radius"]) & alive[:, None]
        hub_loads = at_hub.sum(0)
        overflow = np.maximum(0, hub_loads - self.capacity)
        for h in range(self.n_hubs):                                                   # lowest battery first, capacity-limited
            idx = np.where(at_hub[:, h] & (speed < p["land"]))[0]
            idx = idx[np.argsort(self.battery[idx])][: self.capacity]
            self.battery[idx] = np.minimum(1.0, self.battery[idx] + p["charge"] * dt)

        congestion_loss = float(np.sum(overflow ** 2))
        commitment_violation = float(np.sum((g[:, :-1] - self.committed_curve[:, 1:]) ** 2))
        coordinator_reward = -(congestion_loss + p["lam"] * commitment_violation)
        self.committed_curve = g.copy()
        self.forward_prices = g.copy()

        newly_dead = (self.battery <= 0.0) & alive
        self.dead |= newly_dead
        spot_tolls = np.sum(at_hub * self.forward_prices[:, 0][None, :], axis=1)
        drone_rewards = -p["crash"] * newly_dead.astype(float) - spot_tolls - p["thrust"] * np.sum(a ** 2, axis=1)
        return self._get_obs(), drone_rewards, coordinator_reward, int(newly_dead.sum())
