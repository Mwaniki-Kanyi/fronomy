"""Seeded, unit-consistent charging-hub environment.

Fixes relative to the dossier's starter listing (s.10.1):
  * explicit dt and SI units; speed and acceleration limited by vector norm
  * persistent pad occupancy, FIFO/priority queues and a charging curve
  * energy-to-safe-landing trigger (not a universal 20 % threshold)
  * separation diagnostics (NOT avoidance: there is no safety shield here)
  * input validation and independent per-seed random streams
Not modelled: altitude, obstacles, wind, comms latency, GNSS error, lost-link, CBF shield.
"""
import numpy as np
from .config import Config

MISSION, TO_HUB, WAIT, CHARGING, DEAD = range(5)


class ChargingHubEnv:
    def __init__(self, cfg: Config, policy, seed: int):
        self.cfg, self.policy, self.seed = cfg, policy, int(seed)
        n = cfg.n_drones
        rng = np.random.default_rng(self.seed)
        a = cfg.area_m
        self.hubs = a * np.array([[.25, .25], [.75, .25], [.25, .75], [.75, .75]])   # chat s.1 hub order
        self.n_hubs = len(self.hubs)
        # Common random numbers: everything stochastic is drawn up-front, so every
        # policy sees identical initial conditions and waypoint sequences.
        self.pos = rng.uniform(0, a, (n, 2))
        self.batt = rng.uniform(cfg.init_batt_low, cfg.init_batt_high, n)
        self.wp_table = rng.uniform(0, a, (n, cfg.wp_table_len, 2))
        self.wp_idx = np.zeros(n, dtype=int)
        self.wp = self.wp_table[np.arange(n), 0].copy()
        self.liar = rng.random(n) < cfg.liar_fraction            # drawn from the seed: identical across policies
        self.bias = np.zeros(n)                                   # how far a liar's *claimed* battery sits below truth
        self.charge_start_batt = np.zeros(n)
        self.pad_events = []                                      # pad-meter records consumed by the coordinator adapter
        self.wait_by_drone = np.zeros(n)
        self.vel = np.zeros((n, 2))
        self.state = np.full(n, MISSION)
        self.hub_of = np.full(n, -1)
        self.arrival_t = np.full(n, np.nan)
        self.promised = np.full(n, np.nan)
        self.depart_at = np.full(n, np.nan)
        self.booked = np.zeros(n, bool)
        self.pad_occ = np.full((self.n_hubs, cfg.pads_per_hub), -1)
        self.t = 0.0
        # metrics
        self.missions = 0
        self.deaths = 0
        self.conflict_pair_steps = 0
        self.min_sep = np.inf
        self.waits, self.deviations = [], []
        self.emergency_preemptions = 0
        self.queue_sum = 0.0
        self.queue_peak = 0
        self.busy_pad_steps = 0.0
        self.overflow_sum = 0.0
        self.hover_energy = 0.0
        self.charge_visits = 0
        self.steps = 0
        policy.reset(self)

    # ---------- helpers ----------
    def e_travel(self, d):
        c = self.cfg
        return d / c.v_cruise * c.drain_cruise_per_s

    def hub_dists(self, idx):
        return np.linalg.norm(self.pos[idx][:, None, :] - self.hubs[None], axis=2)

    def _next_wp(self, i):
        self.wp_idx[i] = (self.wp_idx[i] + 1) % self.cfg.wp_table_len
        self.wp[i] = self.wp_table[i, self.wp_idx[i]]

    def claimed_batt(self, idx=None):
        """What the drone's (possibly compromised) software *claims*; equals truth for honest drones."""
        cb = np.maximum(0.0, self.batt - self.bias)
        return cb if idx is None else cb[idx]

    def _shield(self, vel, airborne):
        """Pairwise control-barrier filter on the commanded velocity.
        Barrier h = |p_i - p_j| - d_safe. Enforce d/dt|p_i - p_j| >= -alpha * h by splitting a velocity correction
        along the line of sight, then bound the resulting acceleration by a_max (so braking authority is finite and
        the filter is NOT a formal guarantee when closing speeds exceed what a_max can absorb)."""
        c = self.cfg
        idx = np.where(airborne)[0]
        if idx.size < 2:
            return vel
        p, v0 = self.pos[idx], vel[idx]
        v = v0.copy()
        diff = p[:, None, :] - p[None, :, :]
        d = np.linalg.norm(diff, axis=2)
        np.fill_diagonal(d, np.inf)
        ii, jj = np.where(np.triu(d < c.shield_d_act, 1))
        for a, b in zip(ii, jj):
            n = diff[a, b] / max(d[a, b], 1e-9)
            lim = -c.shield_alpha * max(d[a, b] - c.shield_d_safe, 0.0)
            rel = float(np.dot(v[a] - v[b], n))
            if rel < lim:
                corr = (lim - rel) / 2.0
                v[a] += corr * n
                v[b] -= corr * n
        vn = np.linalg.norm(v, axis=1)
        v *= np.minimum(1.0, c.v_max / np.maximum(vn, 1e-9))[:, None]      # target inside the speed ball
        prev = self.vel[idx]
        dv = v - prev
        dn = np.linalg.norm(dv, axis=1)
        # step toward the target along a segment between two points of the (convex) speed ball: stays inside it
        v = prev + dv * np.minimum(1.0, c.a_max * c.dt / np.maximum(dn, 1e-9))[:, None]
        out = vel.copy()
        out[idx] = v
        return out

    def _validate(self):
        assert np.all(np.isfinite(self.pos)) and np.all(np.isfinite(self.batt))
        assert np.all((self.batt >= 0) & (self.batt <= 1.0 + 1e-9))

    # ---------- one step ----------
    def step(self):
        c, dt, t = self.cfg, self.cfg.dt, self.t
        st = self.state
        self.policy.decide(self, t)

        moving = (st == MISSION) | (st == TO_HUB)
        airborne = moving | (st == WAIT)
        target = np.where((st == TO_HUB)[:, None], self.hubs[np.maximum(self.hub_of, 0)], self.wp)
        to = target - self.pos
        d = np.linalg.norm(to, axis=1)
        brake = np.sqrt(2 * c.a_max * np.maximum(d - 20.0, 0.0)) + 0.5
        vmag = np.minimum(c.v_cruise, brake)
        v_des = to / np.maximum(d, 1e-9)[:, None] * vmag[:, None]
        v_des[~moving] = 0.0
        acc = (v_des - self.vel) / dt
        an = np.linalg.norm(acc, axis=1)
        acc *= np.minimum(1.0, c.a_max / np.maximum(an, 1e-9))[:, None]
        acc[~airborne] = 0.0
        vel = self.vel + acc * dt
        vn = np.linalg.norm(vel, axis=1)
        vel *= np.minimum(1.0, c.v_max / np.maximum(vn, 1e-9))[:, None]
        vel[~airborne] = 0.0
        if c.shield:
            vel = self._shield(vel, airborne)
        self.vel = vel
        self.pos = np.clip(self.pos + vel * dt, 0.0, c.area_m)

        # liars: claimed battery falls (lie_rate_factor - 1) x faster than truth while airborne
        lie = self.liar & airborne
        self.bias[lie] = np.minimum(c.lie_max_bias, self.bias[lie] + (c.lie_rate_factor - 1.0) * c.drain_cruise_per_s * dt)
        drain = (c.drain_cruise_per_s + c.drain_accel_coeff * np.sum(acc ** 2, axis=1)) * dt
        drain[~airborne] = 0.0
        self.hover_energy += float(np.sum(drain[st == WAIT]))
        self.batt = np.maximum(0.0, self.batt - drain)

        dead = airborne & (self.batt <= 0.0)
        for i in np.where(dead)[0]:
            self.state[i] = DEAD
            self.hub_of[i] = -1
            self.booked[i] = False
            self.deaths += 1
        self.vel[dead] = 0.0

        # waypoint / hub arrivals
        d_wp = np.linalg.norm(self.wp - self.pos, axis=1)
        for i in np.where((st == MISSION) & (d_wp < c.wp_radius))[0]:
            self.missions += 1
            self._next_wp(i)
        d_hub = np.linalg.norm(self.pos - self.hubs[np.maximum(self.hub_of, 0)], axis=1)
        for i in np.where((st == TO_HUB) & (d_hub < c.hub_radius))[0]:
            st[i] = WAIT              # keeps flying/decelerating under the accel limit
            self.arrival_t[i] = t

        # pad service
        for h in range(self.n_hubs):
            free = np.where(self.pad_occ[h] == -1)[0]
            # a drone can only land on a pad once it has (almost) stopped: no teleport-stops
            cand = np.where((st == WAIT) & (self.hub_of == h) &
                            (np.linalg.norm(self.vel, axis=1) < 1.0))[0]
            if free.size == 0 or cand.size == 0:
                continue
            order = cand[self.policy.service_order(self, cand)]
            served = order[:free.size]
            for p, i in zip(free, served):
                self.pad_occ[h, p] = i
                st[i] = CHARGING
                self.vel[i] = 0.0
                self.waits.append(t - self.arrival_t[i])
                self.wait_by_drone[i] += t - self.arrival_t[i]
                self.charge_start_batt[i] = self.batt[i]
                self.charge_visits += 1
                if not np.isnan(self.promised[i]):
                    self.deviations.append(t - self.promised[i])
            left = order[free.size:]
            if left.size and np.any(self.batt[served] <= c.emergency_batt) and \
               np.any((self.batt[left] > c.emergency_batt) & (self.promised[left] <= t)):
                self.emergency_preemptions += 1

        # charging
        occ = self.pad_occ >= 0
        if occ.any():
            ids = self.pad_occ[occ]
            self.batt[ids] = np.minimum(1.0, self.batt[ids] + c.charge_rate_per_s * dt)
            done = ids[self.batt[ids] >= c.charge_target]
            for i in done:
                h = self.hub_of[i]
                self.pad_events.append({"drone": int(i), "hub": int(h), "t": t,
                                        "energy_kwh": float((self.batt[i] - self.charge_start_batt[i]) * c.capacity_kwh)})
                self.bias[i] = 0.0
                self.pad_occ[self.pad_occ == i] = -1
                st[i] = MISSION
                self.hub_of[i] = -1
                self.arrival_t[i] = self.promised[i] = self.depart_at[i] = np.nan
                self.booked[i] = False

        # diagnostics
        air = (st == MISSION) | (st == TO_HUB) | (st == WAIT)
        if air.sum() > 1:
            p = self.pos[air]
            d2 = np.sum((p[:, None, :] - p[None]) ** 2, axis=2)
            np.fill_diagonal(d2, np.inf)
            self.min_sep = min(self.min_sep, float(np.sqrt(d2.min())))
            self.conflict_pair_steps += int((d2 < c.conflict_dist ** 2).sum() // 2)
        nwait = int((st == WAIT).sum())
        self.queue_sum += nwait
        self.queue_peak = max(self.queue_peak, nwait)
        self.busy_pad_steps += float(occ.sum())
        loads = np.array([((st == WAIT) | (st == CHARGING))[self.hub_of == h].sum()
                          for h in range(self.n_hubs)])
        self.overflow_sum += float(np.maximum(0, loads - c.pads_per_hub).sum())
        self.t += dt
        self.steps += 1
        self._validate()

    def run(self):
        for _ in range(int(self.cfg.horizon_s / self.cfg.dt)):
            self.step()
        return self.metrics()

    def metrics(self):
        c = self.cfg
        hrs = self.steps * c.dt / 3600.0
        w = np.array(self.waits) if self.waits else np.zeros(1)
        dv = np.abs(np.array(self.deviations)) if self.deviations else np.zeros(1)
        return {
            "missions_per_drone_hr": self.missions / c.n_drones / hrs,
            "energy_failures": self.deaths,
            "wait_mean_s": float(w.mean()),
            "wait_p95_s": float(np.percentile(w, 95)),
            "queue_mean": self.queue_sum / self.steps,
            "queue_peak": self.queue_peak,
            "pad_utilization": self.busy_pad_steps / self.steps / (self.n_hubs * c.pads_per_hub),
            "overflow_mean": self.overflow_sum / self.steps,
            "hover_energy_per_drone": self.hover_energy / c.n_drones,
            "conflict_pairs_per_hr": self.conflict_pair_steps * c.dt / hrs,
            "min_separation_m": self.min_sep if np.isfinite(self.min_sep) else float("nan"),
            "charge_visits": self.charge_visits,
            "commit_dev_mean_s": float(dv.mean()) if self.deviations else float("nan"),
            "commit_dev_p95_s": float(np.percentile(dv, 95)) if self.deviations else float("nan"),
            "emergency_preemptions": self.emergency_preemptions,
        }
