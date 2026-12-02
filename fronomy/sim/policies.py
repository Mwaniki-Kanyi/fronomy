"""Deterministic charging/airspace policies. No learning anywhere (dossier s.17 step 2)."""
import heapq
import numpy as np
from .env import MISSION, TO_HUB, WAIT, CHARGING


class Policy:
    name = "base"

    def reset(self, env):
        pass

    # --- trigger: energy-to-safe-landing aware by default ---
    def wants_charge(self, env, idx):
        e_near = env.e_travel(env.hub_dists(idx).min(axis=1))
        return env.batt[idx] <= e_near + env.cfg.trigger_margin

    def assign(self, env, i, t):          # default: go now to nearest hub
        h = int(np.argmin(np.linalg.norm(env.hubs - env.pos[i], axis=1)))
        self._go(env, i, h)

    def _go(self, env, i, h):
        env.hub_of[i] = h
        env.state[i] = TO_HUB
        env.booked[i] = False

    def service_order(self, env, cand):   # default FIFO by arrival time
        return np.argsort(env.arrival_t[cand], kind="stable")

    def decide(self, env, t):
        idx = np.where((env.state == MISSION) & ~env.booked)[0]
        if idx.size:
            req = idx[self.wants_charge(env, idx)]
            for i in req[np.argsort(env.batt[req], kind="stable")]:
                self.assign(env, int(i), t)
        self._departures(env, t)

    def _departures(self, env, t):
        pass


class FifoNearestFixed(Policy):
    """Source-style baseline: fixed 25 % threshold, nearest hub, FIFO."""
    name = "fifo_nearest_fixed"

    def wants_charge(self, env, idx):
        return env.batt[idx] <= env.cfg.fixed_trigger


class NaiveLocalRush(Policy):
    """The chat's 'standard MARL' failure mode as a scripted stand-in: each drone sees only its own battery,
    rushes the nearest hub below 30 %, and pads serve lowest battery first. No learning is involved."""
    name = "naive_local_rush"

    def wants_charge(self, env, idx):
        return env.batt[idx] <= 0.30

    def service_order(self, env, cand):
        return np.argsort(env.batt[cand], kind="stable")


class FifoNearest(Policy):
    name = "fifo_nearest"


class PriorityNearest(Policy):
    """Nearest hub, lowest battery served first (the starter code's service rule)."""
    name = "priority_nearest"

    def service_order(self, env, cand):
        return np.argsort(env.batt[cand], kind="stable")


class ShortestQueue(Policy):
    """Join the hub with the smallest live estimated wait (no reservations)."""
    name = "shortest_queue"

    def assign(self, env, i, t):
        c = env.cfg
        d = np.linalg.norm(env.hubs - env.pos[i], axis=1)
        feas = env.e_travel(d) + c.hard_reserve <= env.batt[i]
        cost = np.empty(env.n_hubs)
        for h in range(env.n_hubs):
            n_assigned = int(np.sum((env.hub_of == h) & np.isin(env.state, (TO_HUB, WAIT, CHARGING))))
            backlog = max(0, n_assigned - c.pads_per_hub + 1)
            cost[h] = d[h] / c.v_cruise + backlog / c.pads_per_hub * 300.0
        cost[~feas] += 1e6
        self._go(env, i, int(np.argmin(cost)))


class Reservation(Policy):
    """Deterministic coordinator: time-windowed pad reservations, depart-time shaping,
    emergency (low-energy) priority with logged commitment deviations."""
    name = "reservation"

    def _hub_free_times(self, env, h, t):
        c = env.cfg
        free = []
        for p in range(c.pads_per_hub):
            i = env.pad_occ[h, p]
            free.append(t if i < 0 else t + max(0.0, c.charge_target - env.batt[i]) / c.charge_rate_per_s)
        heapq.heapify(free)
        member = np.where((env.hub_of == h) & ~np.isnan(env.promised) &
                          np.isin(env.state, (MISSION, TO_HUB, WAIT)))[0]
        for j in member[np.argsort(env.promised[member], kind="stable")]:
            dj = np.linalg.norm(env.hubs[h] - env.pos[j])
            if env.state[j] == WAIT:
                arr, b_arr = env.arrival_t[j], env.batt[j]
            elif env.state[j] == TO_HUB:
                arr = t + dj / c.v_cruise
                b_arr = env.batt[j] - env.e_travel(dj)
            else:
                arr = env.depart_at[j] + dj / c.v_cruise
                b_arr = env.batt[j] - c.drain_cruise_per_s * max(0.0, arr - t)
            start = max(arr, heapq.heappop(free))
            heapq.heappush(free, start + max(0.0, c.charge_target - b_arr) / c.charge_rate_per_s)
        return free

    def assign(self, env, i, t):
        c = env.cfg
        d = np.linalg.norm(env.hubs - env.pos[i], axis=1)
        b = env.batt[i]
        if b <= env.e_travel(d.min()) + c.hard_reserve + 0.03:   # emergency: nearest, no booking
            self._go(env, i, int(np.argmin(d)))
            return
        best = None
        for h in range(env.n_hubs):
            if env.e_travel(d[h]) + c.hard_reserve + 0.03 > b:
                continue
            arr = t + d[h] / c.v_cruise
            start = max(arr, min(self._hub_free_times(env, h, t)))
            if best is None or (start, d[h]) < (best[0], best[1]):
                best = (start, d[h], h)
        if best is None:
            self._go(env, i, int(np.argmin(d)))
            return
        start, dh, h = best
        travel = dh / c.v_cruise
        latest = t + (b - env.e_travel(dh) - c.hard_reserve - 0.03) / c.drain_cruise_per_s
        depart = max(t, min(start - travel, latest))
        env.hub_of[i], env.promised[i], env.depart_at[i] = h, start, depart
        if depart <= t:
            env.state[i], env.booked[i] = TO_HUB, False
        else:
            env.booked[i] = True

    def _departures(self, env, t):
        c = env.cfg
        idx = np.where((env.state == MISSION) & env.booked)[0]
        for i in idx:
            dh = np.linalg.norm(env.hubs[env.hub_of[i]] - env.pos[i])
            must = env.batt[i] <= env.e_travel(dh) + c.hard_reserve + 0.03
            if env.depart_at[i] <= t or must:
                env.state[i], env.booked[i] = TO_HUB, False

    def service_order(self, env, cand):
        emerg = env.batt[cand] <= env.cfg.emergency_batt
        key = np.where(np.isnan(env.promised[cand]), env.arrival_t[cand], env.promised[cand])
        key = np.where(emerg, -1e9 + env.batt[cand], key)
        return np.argsort(key, kind="stable")


POLICIES = {p.name: p for p in (NaiveLocalRush, FifoNearestFixed, FifoNearest, PriorityNearest, ShortestQueue, Reservation)}


def make_policy(name):
    return POLICIES[name]()
