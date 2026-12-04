"""Drives the benchmark simulator *through the coordinator's signed API*, so the benchmark
exercises authentication, telemetry plausibility checks, reservations and audit logging."""
import numpy as np
from fronomy.sim.policies import Policy
from fronomy.sim.env import MISSION, TO_HUB, WAIT, CHARGING, DEAD
from .config import CoordConfig
from .coordinator import Coordinator
from .security import OperatorClient

STATE_NAME = {MISSION: "mission", TO_HUB: "to_hub", WAIT: "waiting", CHARGING: "charging", DEAD: "dead"}
OPS = {"OP-A": b"key-A-demo-only", "OP-B": b"key-B-demo-only"}
PAD_KEY = b"pad-meter-demo-only"
TEL_PERIOD = 5


class CoordinatorPolicy(Policy):
    name = "fronomy_coordinator"

    def __init__(self, cfg_overrides=None, frames=None, frame_every=30):
        self.over, self.frames, self.frame_every = cfg_overrides or {}, frames, frame_every

    def reset(self, env):
        c = env.cfg
        self.ccfg = CoordConfig(pads_per_hub=c.pads_per_hub, charge_rate_per_s=c.charge_rate_per_s,
                                charge_target=c.charge_target, v_cruise=c.v_cruise,
                                drain_cruise_per_s=c.drain_cruise_per_s, hard_reserve=c.hard_reserve,
                                emergency_batt=c.emergency_batt, b_crit=c.b_crit, capacity_kwh=c.capacity_kwh, **self.over)
        n = c.n_drones
        self.ids = [f"D{i:03d}" for i in range(n)]
        owners = {self.ids[i]: ("OP-A" if i % 2 == 0 else "OP-B") for i in range(n)}
        hubs = {f"H{h}": tuple(env.hubs[h]) for h in range(env.n_hubs)}
        self.coord = Coordinator(self.ccfg, hubs, OPS, owners, b"guidance-demo-key", pad_key=PAD_KEY)
        self.clients = {op: OperatorClient(op, k, self.coord.handle) for op, k in OPS.items()}
        self.pad = OperatorClient("PAD", PAD_KEY, self.coord.handle)
        self.cl = [self.clients[owners[d]] for d in self.ids]
        self.prev = env.state.copy()
        self.retry_at = np.zeros(n)

    def service_order(self, env, cand):
        return np.array(self.coord.priority_order([self.ids[i] for i in cand], env.t), dtype=int)

    def decide(self, env, t):
        co, n = self.coord, len(self.ids)
        for i in range(n):
            if env.state[i] != DEAD and (t == 0 or (int(t) + i) % TEL_PERIOD == 0):
                self.cl[i].telemetry(self.ids[i], t, env.pos[i], env.batt[i], STATE_NAME[env.state[i]],
                                     claimed_batt=env.claimed_batt(i))
        for ev in env.pad_events:                       # independent pad-meter reports (energy actually delivered)
            self.pad.pad_report(f"H{ev['hub']}", self.ids[ev["drone"]], ev["energy_kwh"], t)
        env.pad_events.clear()
        # lifecycle events from state transitions during the previous step
        for i in np.where(env.state != self.prev)[0]:
            s0, s1 = self.prev[i], env.state[i]
            if s1 == WAIT:
                self.cl[i].arrived(self.ids[i], t)
            elif s1 == CHARGING:
                self.cl[i].charging_started(self.ids[i], t)
            elif s0 == CHARGING and s1 == MISSION:
                self.cl[i].charging_done(self.ids[i], t)
        co.tick(t)
        # charge requests (same energy-aware trigger as the baselines)
        idx = np.where((env.state == MISSION) & ~env.booked & (self.retry_at <= t))[0]
        if idx.size:
            req = idx[self.wants_charge(env, idx)]
            for i in req[np.argsort(env.batt[req], kind="stable")]:
                self._request(env, int(i), t)
        for i in np.where((env.state == MISSION) & env.booked)[0]:
            hub = int(env.hub_of[i])
            dh = np.linalg.norm(env.hubs[hub] - env.pos[i])
            must = env.batt[i] <= env.e_travel(dh) + self.ccfg.hard_reserve + self.ccfg.safety_pad
            if env.depart_at[i] <= t or must:
                env.state[i], env.booked[i] = TO_HUB, False
                self.cl[i].call("/v1/depart", {"drone": self.ids[i]}, t)
        self.prev = env.state.copy()
        if self.frames is not None and int(t) % self.frame_every == 0:
            self.frames.append(self._frame(env, t))

    def _request(self, env, i, t):
        r = self.cl[i].reserve(self.ids[i], t)
        d = r.get("decision")
        if d == "defer":
            self.retry_at[i] = t + r["retry_after_s"]
        elif d in ("book", "go_now", "existing"):
            hub = int(r["hub"][1:])
            env.hub_of[i] = hub
            env.promised[i] = np.nan if r["promised_start"] is None else r["promised_start"]
            if r["depart_at"] <= t:
                env.state[i], env.booked[i] = TO_HUB, False
            else:
                env.depart_at[i], env.booked[i] = r["depart_at"], True
        elif d in ("reject", "shadow_recorded"):
            # coordinator unavailable/refused/shadow: safe default is the operator's own nearest-hub rule
            h = int(np.argmin(np.linalg.norm(env.hubs - env.pos[i], axis=1)))
            self._go(env, i, h)
            self.cl[i].call("/v1/dispatched", {"drone": self.ids[i], "hub": f"H{h}"}, t)

    def _frame(self, env, t):
        s = self.coord.status(t)
        s["drones"] = [[round(float(env.pos[i][0])), round(float(env.pos[i][1])), int(env.state[i]),
                        round(float(env.batt[i]), 2)] for i in range(len(self.ids))]
        s["hubs"] = [{"id": h["id"], "pos": h["pos"], "pads": h["pads"], "charging": h["charging"], "queued": h["queued"]}
                     for h in s["hubs"]]
        s.pop("counters", None)
        s["ledger"] = self.coord.status(t)["ledger"]; s["curve"] = self.coord.status(t)["curve"]
        return s
