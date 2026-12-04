"""Regional coordinator ('central bank' layer, chat s.2): deterministic reservations, forward price curve with a
commitment rule, Hall's two battery regimes, token ledger (escrow / tolls / slashing / rebates), attested telemetry,
pad energy audit, signed Merkle-rooted guidance, event-sourced recovery.

Advisory only: it never commands an aircraft. Hard safety constraints live outside this package."""
import hashlib, heapq, hmac, math
from .config import CoordConfig
from .auditlog import AuditLog
from .ledger import Ledger
from .pricing import ForwardCurve, congestion_price, merkle_root
from .security import (Authenticator, AuthError, TokenBucket, attest, canonical, device_key, sign, verify_guidance)

ACTIVE = ("BOOKED", "ENROUTE", "ARRIVED", "CHARGING")
QUEUED = ("BOOKED", "ENROUTE", "ARRIVED")


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _is_num(v):
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)


def _msg_hash(msg):
    return hashlib.sha256(canonical({k: v for k, v in msg.items() if k not in ("hash", "sig")}).encode()).hexdigest()


class Coordinator:
    def __init__(self, cfg: CoordConfig, hubs, operators, drones, guidance_key: bytes, log=None,
                 balances=None, pad_key: bytes = None):
        self.cfg = cfg
        self.hubs = {h: {"pos": tuple(p), "pads": cfg.pads_per_hub} for h, p in hubs.items()}
        self.drone_op = dict(drones)
        self.op_keys = dict(operators)
        keys = dict(operators)
        if pad_key is not None:
            keys["PAD"] = pad_key
        self.auth = Authenticator(keys, cfg.max_skew_s)
        self.gkey = guidance_key
        self.log = log or AuditLog()
        self.ledger = Ledger(balances if balances is not None else {o: cfg.initial_balance for o in operators})
        self.curve = ForwardCurve(cfg.price)
        self.tel, self.strikes, self.base = {}, {}, {}
        self.res, self.res_of, self.next_rid = {}, {}, 1
        self.buckets, self.tbuckets = {}, {}
        self.guidance_msgs, self.version, self.last_issue = [], 0, -1e18
        self._last_guidance_hash = "0" * 64
        self._shock_until = -1e18
        self.shadow = []
        self.deviations = []
        self.equivocation_claims = set()
        self.counters = {k: 0 for k in (
            "telemetry_ok", "telemetry_rejected", "auth_rejected", "rate_limited", "quota_rejected",
            "bookings", "emergencies", "h2m_bookings", "deferrals", "no_show_releases", "revisions",
            "untrusted_demotions", "audit_violations", "bumps", "escrow_rejected", "equivocation_rebates")}

    # ------------------------------------------------------------------ helpers
    def e_travel(self, d):
        return d / self.cfg.v_cruise * self.cfg.drain_cruise_per_s

    def _commit(self, kind, data, now):
        self.log.append(kind, data, now)
        self._apply(kind, data)

    def _ledger(self, data, now):
        self._commit("ledger", data, now)

    def _apply(self, kind, d):
        if kind == "res_created":
            r = dict(d)
            self.res[r["rid"]] = r
            self.res_of[r["drone"]] = r["rid"]
            self.next_rid = max(self.next_rid, r["rid"] + 1)
        elif kind == "res_status":
            r = self.res[d["rid"]]
            r.update({k: v for k, v in d.items() if k != "rid"})
            if r["status"] in ("DONE", "CANCELLED") and self.res_of.get(r["drone"]) == r["rid"]:
                del self.res_of[r["drone"]]
        elif kind == "res_revised":
            self.res[d["rid"]].update(promised_start=d["promised_start"])
        elif kind == "capacity_set":
            self.hubs[d["hub"]]["pads"] = d["pads"]
        elif kind == "ledger":
            self.ledger.apply(d)
        elif kind == "guidance":
            self.version = max(self.version, d["version"])
            self._last_guidance_hash = d["hash"]
        elif kind == "security":
            ev = d.get("event")
            if ev == "equivocation_proven":
                self.equivocation_claims.add(d["version"])
            drone = d.get("drone")
            if drone:
                if "strikes" in d:
                    self.strikes[drone] = max(self.strikes.get(drone, 0), d["strikes"])
                elif ev == "audit_violation":
                    self.strikes[drone] = max(self.strikes.get(drone, 0), self.cfg.strikes_untrusted)

    @classmethod
    def recover(cls, entries, cfg, hubs, operators, drones, guidance_key, balances=None, pad_key=None):
        """Rebuild reservations, capacities, ledger, guidance sequence/head, strikes and equivocation claims
        by replaying the verified audit log.
        NOT recovered: telemetry (drones re-send), replay-protection counters, the promised price curve."""
        ok, bad = AuditLog.verify(entries)
        if not ok:
            raise ValueError(f"audit log corrupt at entry {bad}")
        log = AuditLog()
        log.entries = list(entries)
        c = cls(cfg, hubs, operators, drones, guidance_key, log, balances, pad_key)
        for e in entries:
            c._apply(e["kind"], e["data"])
        return c

    # ------------------------------------------------------------------ telemetry and regimes
    def ingest_telemetry(self, drone, t, pos, batt, state, now, att=None):
        c = self.cfg
        if (not _is_num(t) or not _is_num(batt) or not (0.0 <= batt <= 1.0)
                or not isinstance(pos, (list, tuple)) or len(pos) != 2 or not all(_is_num(x) for x in pos)
                or not isinstance(state, str) or (att is not None and not isinstance(att, str))):
            return self._reject_tel(drone, "malformed", now)
        attested = False
        if att is not None:
            expect = attest(device_key(self.op_keys[self.drone_op[drone]], drone), drone, t, batt)
            if not hmac.compare_digest(expect, att):
                return self._reject_tel(drone, "bad_attestation", now)
            attested = True
        prev = self.tel.get(drone)
        low_claim = None                                  # an understated battery claim (the spoofing direction)
        if prev and t > prev["t"]:
            dt = t - prev["t"]
            if batt < prev["batt"] - c.max_drain_factor * c.drain_cruise_per_s * dt - 0.01:
                low_claim = "implausible_battery_drop"
            elif batt > prev["batt"] + 0.005 and "charging" not in (state, prev["state"]):
                return self._reject_tel(drone, "implausible_battery_rise", now)
            if _dist(pos, prev["pos"]) > c.max_speed_factor * c.v_cruise * dt + 30.0:
                return self._reject_tel(drone, "implausible_position_jump", now)
        elif prev and t <= prev["t"]:
            return self._reject_tel(drone, "stale_or_duplicate", now)
        # dead reckoning: since the last charged state, battery cannot have fallen faster than the physical bound
        base = self.base.get(drone)
        if low_claim is None and c.energy_check and base and state != "charging":
            if batt < base[1] - c.max_drain_factor * c.drain_cruise_per_s * max(0.0, t - base[0]) - c.energy_margin:
                low_claim = "inconsistent_with_energy_model"
        if low_claim:
            self._reject_tel(drone, low_claim, now)       # strike + audit-log entry
            if base and c.energy_check:
                # Do not go blind on this drone: schedule it from the energy model's estimate, without privileges.
                est = max(0.0, base[1] - c.model_drain_factor * c.drain_cruise_per_s * max(0.0, t - base[0]))
                self.tel[drone] = {"t": t, "pos": tuple(pos), "batt": est, "state": state, "attested": False,
                                   "overridden": True}
                return {"ok": False, "reason": low_claim, "used_model_estimate": True}
            return {"ok": False, "reason": low_claim}
        if state == "charging" or base is None:
            self.base[drone] = (t, batt)
        self.tel[drone] = {"t": t, "pos": tuple(pos), "batt": batt, "state": state, "attested": attested}
        self.counters["telemetry_ok"] += 1
        return {"ok": True}

    def _reject_tel(self, drone, reason, now):
        self.counters["telemetry_rejected"] += 1
        self.strikes[drone] = self.strikes.get(drone, 0) + 1
        self.log.append("security", {"drone": drone, "event": reason, "strikes": self.strikes[drone]}, now)
        return {"ok": False, "reason": reason}

    def trusted(self, drone):
        return self.strikes.get(drone, 0) < self.cfg.strikes_untrusted

    def privileged(self, drone):
        """May this drone claim priority? Needs good standing and (by default) an attested battery reading."""
        t = self.tel.get(drone)
        return bool(t) and self.trusted(drone) and (t["attested"] or not self.cfg.require_attestation)

    def regime(self, drone):
        """Hall's split: 'h2m' (hand-to-mouth, b <= b_crit, price-insensitive, priority) vs 'smoother'."""
        t = self.tel.get(drone)
        return "h2m" if t and self.privileged(drone) and t["batt"] <= self.cfg.b_crit else "smoother"

    # ------------------------------------------------------------------ scheduling and pricing
    def _schedule(self, hub, now, max_tier=9):
        """Greedy multi-server projection of one hub. Returns (free_heap, intervals, projected_start_by_rid).
        Queue members with tier > max_tier are ignored (used to price a priority insertion)."""
        c, pads = self.cfg, self.hubs[hub]["pads"]
        ends, intervals, proj = [], [], {}
        for r in self.res.values():
            if r["hub"] == hub and r["status"] == "CHARGING":
                b = self.tel.get(r["drone"], {}).get("batt", c.charge_target)
                e = now + max(0.0, c.charge_target - b) / c.charge_rate_per_s
                ends.append(e)
                intervals.append((now, e))
        ends.sort()
        if pads <= 0:
            return [math.inf], intervals, proj
        if len(ends) > pads:
            ends = ends[len(ends) - pads:]
        free = ends + [now] * max(0, pads - len(ends))
        heapq.heapify(free)
        q = [r for r in self.res.values() if r["hub"] == hub and r["status"] in QUEUED and r["tier"] <= max_tier]
        q.sort(key=lambda r: (r["tier"], r["promised_start"] if r["promised_start"] is not None else r["arr_est"]))
        for r in q:
            arr = r["arrived_t"] if r["status"] == "ARRIVED" else max(r["arr_est"], now)
            start = max(arr, heapq.heappop(free))
            end = start + max(0.0, c.charge_target - r["b_arr"]) / c.charge_rate_per_s
            heapq.heappush(free, end)
            intervals.append((start, end))
            proj[r["rid"]] = start
        return free, intervals, proj

    def _price(self, hub, t, intervals):
        """Promised price for the slot containing time t, or the congestion price implied by the projection."""
        slot = int(t // self.cfg.slot_s)
        pads = max(1, self.hubs[hub]["pads"])
        busy = sum(1 for a, b in intervals if a <= t < b)
        return slot, self.curve.price_at(hub, slot, congestion_price(busy / pads, self.cfg.price))

    def recommend(self, drone, now):
        """Pure function of current state: what would the coordinator tell this drone to do?"""
        c = self.cfg
        tel = self.tel.get(drone)
        if tel is None or now - tel["t"] > c.stale_s:
            return {"decision": "reject", "reason": "stale_telemetry"}
        b, pos = tel["batt"], tel["pos"]
        d = {h: _dist(pos, v["pos"]) for h, v in self.hubs.items()}
        avail = [h for h, v in self.hubs.items() if v["pads"] > 0]
        near = min(avail, key=d.get) if avail else min(d, key=d.get)
        floor = c.hard_reserve + c.safety_pad
        priv = self.privileged(drone)
        regime = self.regime(drone)

        def go_now(hub):
            arr = now + d[hub] / c.v_cruise
            _, iv, _ = self._schedule(hub, now)
            slot, price = self._price(hub, arr, iv)
            mult = c.price.h2m_premium if priv else 1.0
            return {"decision": "go_now", "hub": hub, "emergency": priv, "tier": 0 if priv else 2, "regime": "critical",
                    "promised_start": None, "arr_est": arr, "b_arr": b - self.e_travel(d[hub]), "depart_at": now,
                    "demoted": not priv, "price": price, "slot": slot,
                    "toll_est": price * mult * max(0.0, c.charge_target - b) / c.charge_rate_per_s / 60}

        if b <= self.e_travel(d[near]) + floor:
            return go_now(near)
        best = None
        tier = 1 if regime == "h2m" else 2
        for h in avail:
            if self.e_travel(d[h]) + floor > b:
                continue
            _, iv_all, _ = self._schedule(h, now)
            free, _, _ = self._schedule(h, now, max_tier=tier)       # an h2m insertion only waits for tiers <= 1
            arr = now + d[h] / c.v_cruise
            start = max(arr, min(free))
            b_arr = b - self.e_travel(d[h])
            dur_min = max(0.0, c.charge_target - b_arr) / c.charge_rate_per_s / 60
            slot, price = self._price(h, start, iv_all)
            phi = 0.0 if regime == "h2m" else c.phi_smooth                      # Hall: hand-to-mouth ignores the toll
            cost = phi * price * dur_min + c.w_time * (start - now) / 60.0
            if best is None or (cost, d[h]) < (best[0], best[1]):
                best = (cost, d[h], h, arr, start, slot, price, dur_min)
        if best is None:
            return go_now(near)
        _, dh, h, arr, start, slot, price, dur_min = best
        travel = dh / c.v_cruise
        slack_s = (b - self.e_travel(dh) - floor) / c.drain_cruise_per_s
        wait = start - arr
        # Avoid deferring a smoother whose battery would drop into h2m before retry, turning it into a bump.
        if (tier == 2 and wait > c.max_projected_wait_s and slack_s > c.min_slack_for_defer_s
                and b - c.drain_cruise_per_s * (c.defer_retry_s + travel) > c.b_crit + c.safety_pad):
            return {"decision": "defer", "retry_after_s": c.defer_retry_s, "projected_wait_s": wait, "hub": h}
        depart = max(now, min(start - travel, now + slack_s))
        mult = c.price.h2m_premium if tier == 1 else 1.0
        return {"decision": "book", "hub": h, "promised_start": start, "depart_at": depart, "arr_est": depart + travel,
                "emergency": False, "tier": tier, "regime": regime, "slot": slot, "price": price,
                "toll_est": price * dur_min * mult, "projected_wait_s": wait,
                "b_arr": b - c.drain_cruise_per_s * (depart - now + travel)}

    # ------------------------------------------------------------------ lifecycle
    def request_charge(self, drone, now):
        c = self.cfg
        if drone in self.res_of:
            r = self.res[self.res_of[drone]]
            return {"decision": "existing", **{k: r[k] for k in ("hub", "promised_start", "depart_at", "emergency")}}
        bkt = self.buckets.setdefault(drone, TokenBucket(*c.reserve_bucket))
        if not bkt.allow(now):
            self.counters["rate_limited"] += 1
            return {"decision": "reject", "reason": "rate_limited"}
        op = self.drone_op[drone]
        if sum(1 for r in self.res.values() if r["status"] in ACTIVE and self.drone_op[r["drone"]] == op) \
                >= c.max_active_res_per_operator:
            self.counters["quota_rejected"] += 1
            self.log.append("security", {"drone": drone, "event": "operator_quota", "operator": op}, now)
            return {"decision": "reject", "reason": "operator_quota"}
        rec = self.recommend(drone, now)
        if rec["decision"] in ("reject", "defer"):
            if rec["decision"] == "defer":
                self.counters["deferrals"] += 1
            return rec
        if c.mode == "shadow":
            self.shadow.append({"drone": drone, "t": now, "rec_hub": rec["hub"], "rec_decision": rec["decision"],
                                "rec_wait_s": rec.get("projected_wait_s", 0.0), "actual_hub": None})
            return {"decision": "shadow_recorded", "hub": rec["hub"]}
        tier = rec["tier"]
        escrow = 0.0
        if tier == 2 and rec["decision"] == "book":                 # Sybil defence: reservations cost real tokens
            escrow = c.price.escrow_ratio * rec["toll_est"]
            if not self.ledger.can_escrow(op, escrow):
                self.counters["escrow_rejected"] += 1
                return {"decision": "reject", "reason": "insufficient_escrow"}
        if rec.get("demoted"):
            self.counters["untrusted_demotions"] += 1
        before = self._schedule(rec["hub"], now)[2] if tier == 1 else {}
        status = "ENROUTE" if rec["depart_at"] <= now else "BOOKED"
        rid = self.next_rid
        self._commit("res_created", {
            "rid": rid, "drone": drone, "hub": rec["hub"], "status": status, "created": now, "tier": tier,
            "regime": rec["regime"], "promised_start": rec["promised_start"], "depart_at": rec["depart_at"],
            "arr_est": rec["arr_est"], "b_arr": rec["b_arr"], "emergency": bool(rec["emergency"]),
            "price_lock": rec["price"], "slot": rec["slot"], "escrowed": escrow > 0, "arrived_t": None,
            "actual_start": None, "claim_batt": None, "pad_energy": None, "preempted": False}, now)
        if escrow > 0:
            self._ledger({"op": "escrow_hold", "operator": op, "rid": rid, "amount": escrow}, now)
        if rec["decision"] == "book":
            self.curve.lock(rec["hub"], rec["slot"])
        if tier == 1:
            self.counters["h2m_bookings"] += 1
            self._bump_check(rec["hub"], before, drone, rec, now)
        self.counters["emergencies" if rec["emergency"] else "bookings"] += 1
        return rec

    def _bump_check(self, hub, before, claimer, rec, now):
        """An h2m insertion may delay later-promised smoothers. Their promise is revised, logged and compensated by
        the claimer's operator (priority is paid for, not free)."""
        _, _, after = self._schedule(hub, now)
        for rid, s0 in before.items():
            r = self.res[rid]
            shift = after.get(rid, s0) - s0
            if r["tier"] == 2 and r["promised_start"] is not None and shift > self.cfg.deviation_tolerance_s:
                self._commit("res_revised", {"rid": rid, "promised_start": r["promised_start"] + shift,
                                             "reason": "h2m_priority"}, now)
                self.counters["bumps"] += 1
                self.log.append("commitment_exception", {"rid": rid, "shift_s": shift, "reason": "h2m_priority",
                                                         "claimer": claimer}, now)
                amt = shift / 60.0 * r["price_lock"]
                self._ledger({"op": "transfer", "from": self.drone_op[claimer], "to": self.drone_op[r["drone"]],
                              "amount": amt, "drone": r["drone"]}, now)

    def _set(self, rid, now, **kw):
        self._commit("res_status", {"rid": rid, **kw}, now)

    def dispatched(self, drone, hub, now):
        """Shadow mode: the operator decided to send `drone` to `hub` (observed, not recommended)."""
        tel = self.tel.get(drone)
        if drone in self.res_of or tel is None:
            return
        d = _dist(tel["pos"], self.hubs[hub]["pos"])
        self._commit("res_created", {
            "rid": self.next_rid, "drone": drone, "hub": hub, "status": "ENROUTE", "created": now, "tier": 2,
            "regime": "observed", "promised_start": None, "depart_at": now, "arr_est": now + d / self.cfg.v_cruise,
            "b_arr": tel["batt"] - self.e_travel(d), "emergency": False, "price_lock": None, "slot": None,
            "escrowed": False, "arrived_t": None, "actual_start": None, "claim_batt": None, "pad_energy": None,
            "preempted": False}, now)

    def depart_now(self, drone, now):
        rid = self.res_of.get(drone)
        if not rid:
            return False
        st = self.res[rid]["status"]
        if st == "BOOKED":
            self._set(rid, now, status="ENROUTE")
            return True
        return st == "ENROUTE"

    def arrived(self, drone, now, hub=None):
        if drone not in self.res_of and hub:
            self.dispatched(drone, hub, now)
        rid = self.res_of.get(drone)
        if not rid:
            return False
        st = self.res[rid]["status"]
        if st == "ARRIVED":
            return True
        if st not in ("BOOKED", "ENROUTE"):
            return False
        self._set(rid, now, status="ARRIVED", arrived_t=now)
        for s in self.shadow:
            if s["drone"] == drone and s["actual_hub"] is None:
                s["actual_hub"] = self.res[rid]["hub"]; s["arrived_t"] = now
        return True

    def charging_started(self, drone, now):
        rid = self.res_of.get(drone)
        if not rid:
            return False
        r = self.res[rid]
        if r["status"] not in ("BOOKED", "ENROUTE", "ARRIVED"):
            return False
        if r["emergency"]:
            for o in self.res.values():
                if o["hub"] == r["hub"] and o["status"] == "ARRIVED" and o["promised_start"] is not None \
                        and o["promised_start"] <= now and not o["emergency"] and o["tier"] > r["tier"]:
                    self._set(o["rid"], now, preempted=True)
        claim = self.tel.get(drone, {}).get("batt")
        was_escrowed = r["escrowed"]                       # read BEFORE the commit mutates the record
        self._set(rid, now, status="CHARGING", actual_start=now, claim_batt=claim, escrowed=False)
        if was_escrowed:
            self._ledger({"op": "escrow_release", "rid": rid}, now)
        if r["tier"] <= 1 and r["price_lock"] is not None:       # hand-to-mouth: toll deferred as debt
            est = r["price_lock"] * self.cfg.price.h2m_premium * max(0.0, self.cfg.charge_target - (claim or 0.0)) \
                / self.cfg.charge_rate_per_s / 60.0
            self._ledger({"op": "debt_open", "operator": self.drone_op[drone], "drone": drone, "amount": est}, now)
        if r["promised_start"] is not None:
            dev = now - r["promised_start"]
            reason = "ok" if abs(dev) <= self.cfg.deviation_tolerance_s else (
                "emergency_preempt" if r["preempted"] else ("late_start" if dev > 0 else "early_start"))
            self.deviations.append((abs(dev), reason))
            if reason != "ok":
                self.log.append("commitment_exception", {"drone": drone, "rid": rid, "dev_s": dev, "reason": reason}, now)
        for s in self.shadow:
            if s["drone"] == drone and s.get("arrived_t") is not None and "actual_start" not in s:
                s["actual_start"] = now
        return True

    def pad_report(self, hub, drone, energy_kwh, now):
        """Pad-side meter (independent of the drone): energy actually delivered in the session."""
        rid = self.res_of.get(drone)
        if rid and self.res[rid]["status"] == "CHARGING" and self.res[rid]["hub"] == hub:
            self._set(rid, now, pad_energy=float(energy_kwh))
            return True
        return False

    def charging_done(self, drone, now):
        rid = self.res_of.get(drone)
        if not rid or self.res[rid]["status"] != "CHARGING":
            return False
        r, c, op = self.res[rid], self.cfg, self.drone_op[drone]
        if r["price_lock"] is not None and r["actual_start"] is not None:
            minutes = (now - r["actual_start"]) / 60.0
            mult = c.price.h2m_premium if r["tier"] <= 1 else 1.0
            amount = r["price_lock"] * minutes * mult
            self._ledger({"op": "toll", "operator": op, "drone": drone, "amount": amount,
                          "premium": r["price_lock"] * minutes * (mult - 1.0)}, now)
            if r["tier"] <= 1:
                self._ledger({"op": "debt_settle", "drone": drone}, now)
            if c.audit and r["pad_energy"] is not None and r["claim_batt"] is not None:
                expected = max(0.0, c.charge_target - r["claim_batt"]) * c.capacity_kwh
                if expected > 0 and r["pad_energy"] < expected * (1.0 - c.price.audit_tol):
                    fine = c.price.slash_multiple * amount
                    self._ledger({"op": "slash", "operator": op, "drone": drone, "amount": fine}, now)
                    self.strikes[drone] = self.strikes.get(drone, 0) + c.strikes_untrusted
                    self.counters["audit_violations"] += 1
                    self.log.append("security", {"event": "audit_violation", "drone": drone, "claimed_kwh": expected,
                                                 "delivered_kwh": r["pad_energy"], "fine": fine,
                                                 "strikes": self.strikes[drone]}, now)
        self._set(rid, now, status="DONE")
        return True

    def priority_order(self, drones, now):
        """Service order for drones waiting at one hub: critical, then hand-to-mouth tier, then promised start."""
        keys = []
        for d in drones:
            r = self.res.get(self.res_of.get(d))
            tel = self.tel.get(d, {})
            b = tel.get("batt", 1.0)
            priv = self.privileged(d)
            if r is not None and priv and b <= self.cfg.emergency_batt:
                keys.append((0, b))
            elif r is None:
                keys.append((2, now))
            else:
                base_tier = r["tier"] if r["tier"] else 1
                eff_tier = min(base_tier, 1) if (priv and b <= self.cfg.b_crit) else base_tier
                if eff_tier == 1:
                    keys.append((1, b))
                else:
                    keys.append((eff_tier, r["promised_start"] if r["promised_start"] is not None else (r["arrived_t"] or now)))
        return sorted(range(len(drones)), key=lambda i: keys[i])

    # ------------------------------------------------------------------ capacity faults and ticks
    def set_hub_capacity(self, hub, pads, now, reason):
        self._commit("capacity_set", {"hub": hub, "pads": pads, "reason": reason}, now)
        self._shock_until = now + self.cfg.slot_s                 # structural shock: curve may be re-based once
        _, _, proj = self._schedule(hub, now)
        for rid, s in proj.items():
            r = self.res[rid]
            if r["promised_start"] is not None and not r["emergency"] and s > r["promised_start"] + self.cfg.deviation_tolerance_s:
                self._commit("res_revised", {"rid": rid, "promised_start": s, "reason": reason}, now)
                self.counters["revisions"] += 1
                self.log.append("commitment_exception", {"rid": rid, "new_start": s, "reason": reason}, now)

    def tick(self, now):
        c = self.cfg
        for r in list(self.res.values()):
            if r["status"] in ("BOOKED", "ENROUTE") and r["promised_start"] is not None \
                    and now > r["promised_start"] + c.noshow_grace_s:
                was_escrowed = r["escrowed"]
                self._set(r["rid"], now, status="CANCELLED", reason="no_show", escrowed=False)
                if was_escrowed:
                    self._ledger({"op": "escrow_burn", "rid": r["rid"]}, now)     # Sybil / no-show cost
                self.counters["no_show_releases"] += 1
                self.log.append("commitment_exception", {"rid": r["rid"], "drone": r["drone"], "reason": "no_show"}, now)
            elif r["status"] == "ARRIVED" and r["arrived_t"] is not None:
                tel_t = self.tel.get(r["drone"], {}).get("t", r["arrived_t"])
                if now - r["arrived_t"] > c.noshow_grace_s and now - tel_t > c.noshow_grace_s:
                    self._set(r["rid"], now, status="CANCELLED", reason="lost_contact", escrowed=False)
                    self.log.append("commitment_exception", {"rid": r["rid"], "drone": r["drone"], "reason": "lost_contact"}, now)
        if now >= self.last_issue + c.slot_s:
            self.publish_guidance(now)

    # ------------------------------------------------------------------ forward guidance
    def publish_guidance(self, now):
        c = self.cfg
        self.version += 1
        fs = int(now // c.slot_s)
        shock = now <= self._shock_until
        hubs = {}
        for h, v in self.hubs.items():
            _, iv, _ = self._schedule(h, now)
            slots, targets = [], []
            for k in range(c.horizon_slots):
                t0, t1 = (fs + k) * c.slot_s, (fs + k + 1) * c.slot_s
                mid = max(now, (t0 + t1) / 2)
                busy = sum(1 for a, b in iv if a <= mid < b)
                targets.append(congestion_price(busy / max(1, v["pads"]), c.price))
                slots.append({"t0": t0, "t1": t1, "busy": busy, "free": max(0, v["pads"] - busy),
                              "starts": sum(1 for a, _ in iv if t0 <= a < t1)})
            prices = self.curve.refresh(h, fs, targets, shock)
            for s_, p_ in zip(slots, prices):
                s_["price"] = round(p_, 6)
            hubs[h] = {"pads": v["pads"], "slots": slots}
        prev = self.guidance_msgs[-1]["hash"] if self.guidance_msgs else self._last_guidance_hash
        msg = {"version": self.version, "issued_at": now, "valid_until": now + c.slot_s, "prev": prev, "hubs": hubs,
               "merkle_root": merkle_root([canonical(hubs[h]).encode() for h in sorted(hubs)]),
               "exceptions": "emergency_priority, h2m_priority(compensated), capacity_fault, no_show_release (each logged)"}
        msg["hash"] = _msg_hash(msg)
        msg["sig"] = sign(self.gkey, {k: v for k, v in msg.items() if k != "sig"})
        self.guidance_msgs.append(msg)
        self.guidance_msgs = self.guidance_msgs[-200:]
        self._last_guidance_hash = msg["hash"]
        self.last_issue = now
        self.log.append("guidance", {"version": self.version, "hash": msg["hash"]}, now)
        return msg

    def claim_equivocation(self, operator, a, b, now):
        """Two validly signed guidance messages with the same version but different content prove a broken
        promise; the claimant is rebated (chat s.3 attack 4). HMAC signing means any key holder could forge this:
        production needs asymmetric signatures."""
        if not isinstance(a, dict) or not isinstance(b, dict) or not all(
                k in m for m in (a, b) for k in ("version", "hash", "sig")):
            return {"ok": False, "reason": "not_equivocation"}
        ok = (verify_guidance(a, self.gkey) and verify_guidance(b, self.gkey) and a["version"] == b["version"]
              and _msg_hash(a) == a["hash"] and _msg_hash(b) == b["hash"] and a["hash"] != b["hash"])
        if not ok:
            return {"ok": False, "reason": "not_equivocation"}
        if a["version"] in self.equivocation_claims:
            return {"ok": False, "reason": "already_rebated"}
        self.equivocation_claims.add(a["version"])
        self._ledger({"op": "rebate", "operator": operator, "drone": None, "amount": self.cfg.price.equivocation_rebate}, now)
        self.counters["equivocation_rebates"] += 1
        self.log.append("security", {"event": "equivocation_proven", "version": a["version"], "claimant": operator}, now)
        return {"ok": True, "rebate": self.cfg.price.equivocation_rebate}

    # ------------------------------------------------------------------ API surface
    def handle(self, path, env, now):
        if not isinstance(env, dict):
            self.counters["auth_rejected"] += 1
            return {"ok": False, "reason": "bad_request"}
        try:
            self.auth.verify(env.get("operator"), env.get("body"), env.get("sig"), now)
        except AuthError as e:
            self.counters["auth_rejected"] += 1
            self.log.append("security", {"event": "auth_rejected", "reason": str(e), "operator": env.get("operator")}, now)
            return {"ok": False, "reason": str(e)}
        op, b = env["operator"], env["body"]
        if path == "/v1/pad_report":
            if op != "PAD":
                return {"ok": False, "reason": "forbidden"}
            hub, drone, ekwh = b.get("hub"), b.get("drone"), b.get("energy_kwh")
            if not isinstance(hub, str) or hub not in self.hubs or not isinstance(drone, str) \
                    or drone not in self.drone_op or not _is_num(ekwh) or ekwh < 0.0:
                return {"ok": False, "reason": "malformed"}
            return {"ok": self.pad_report(hub, drone, ekwh, now)}
        if op == "PAD":
            return {"ok": False, "reason": "forbidden"}
        if path == "/v1/equivocation_claim":
            return self.claim_equivocation(op, b.get("a"), b.get("b"), now)
        drone = b.get("drone")
        if not isinstance(drone, str) or self.drone_op.get(drone) != op:
            self.log.append("security", {"event": "drone_not_owned", "operator": op, "drone": drone}, now)
            return {"ok": False, "reason": "forbidden"}
        if path == "/v1/telemetry":
            tb = self.tbuckets.setdefault(op, TokenBucket(*self.cfg.telemetry_bucket))
            if not tb.allow(now):
                self.counters["rate_limited"] += 1
                return {"ok": False, "reason": "rate_limited"}
            if not all(k in b for k in ("t", "pos", "batt", "state")):
                return self._reject_tel(drone, "malformed", now)
            return self.ingest_telemetry(drone, b["t"], b["pos"], b["batt"], b["state"], now, b.get("att"))
        if path == "/v1/reserve":
            return {"ok": True, **self.request_charge(drone, now)}
        if path == "/v1/dispatched":
            hub = b.get("hub")
            if not isinstance(hub, str) or hub not in self.hubs:
                return {"ok": False, "reason": "unknown_hub"}
            self.dispatched(drone, hub, now); return {"ok": True}
        if path == "/v1/depart":
            ok = self.depart_now(drone, now)
            return {"ok": ok, **({} if ok else {"reason": "invalid_state"})}
        if path == "/v1/arrived":
            hub = b.get("hub")
            if hub is not None and (not isinstance(hub, str) or hub not in self.hubs):
                return {"ok": False, "reason": "unknown_hub"}
            ok = self.arrived(drone, now, hub)
            return {"ok": ok, **({} if ok else {"reason": "invalid_state"})}
        if path == "/v1/charging_started":
            ok = self.charging_started(drone, now)
            return {"ok": ok, **({} if ok else {"reason": "invalid_state"})}
        if path == "/v1/charging_done":
            ok = self.charging_done(drone, now)
            return {"ok": ok, **({} if ok else {"reason": "invalid_state"})}
        return {"ok": False, "reason": "unknown_path"}

    # ------------------------------------------------------------------ reporting
    def status(self, now):
        hubs = []
        for h, v in self.hubs.items():
            rs = [r for r in self.res.values() if r["hub"] == h]
            hubs.append({"id": h, "pos": v["pos"], "pads": v["pads"],
                         "charging": sum(r["status"] == "CHARGING" for r in rs),
                         "queued": sum(r["status"] in QUEUED for r in rs)})
        dev = sorted(d for d, _ in self.deviations)
        return {"t": now, "mode": self.cfg.mode, "guidance_version": self.version, "hubs": hubs,
                "drones": [{"id": d, "x": t["pos"][0], "y": t["pos"][1], "b": round(t["batt"], 3), "s": t["state"]}
                           for d, t in self.tel.items()],
                "counters": dict(self.counters),
                "commit_dev_p95_s": dev[int(0.95 * (len(dev) - 1))] if dev else None,
                "ledger": {k: round(v, 3) for k, v in self.ledger.totals.items()},
                "curve": {"commitment_penalty": round(self.curve.penalty_total, 4),
                          "mean_abs_revision": round(self.curve.mean_abs_revision(), 4),
                          "max_revision": round(self.curve.max_revision, 4)},
                "untrusted": sorted(d for d in self.strikes if not self.trusted(d)),
                "audit_entries": len(self.log.entries), "audit_head": self.log.head[:12]}

    def shadow_report(self):
        done = [s for s in self.shadow if s.get("actual_start") is not None]
        if not done:
            return {"n": 0, "note": "no completed shadow observations yet"}
        act = [s["actual_start"] - s["arrived_t"] for s in done]
        rec = [s["rec_wait_s"] for s in done]
        agree = sum(s["rec_hub"] == s["actual_hub"] for s in done) / len(done)
        return {"n": len(done), "hub_agreement": agree, "mean_actual_wait_s": sum(act) / len(done),
                "mean_projected_wait_at_recommended_hub_s": sum(rec) / len(done),
                "estimated_avoidable_wait_s": sum(max(0.0, a - r) for a, r in zip(act, rec)) / len(done),
                "caveat": "counterfactual estimate from the coordinator's own projection; not a measured outcome"}
