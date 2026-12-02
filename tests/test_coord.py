import sys, os, unittest, copy
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fronomy.coord import CoordConfig, Coordinator, AuditLog, OperatorClient, sign
from fronomy.coord.security import verify_guidance, detect_equivocation

HUBS = {"H0": (1250, 1250), "H1": (3750, 3750)}
OPS = {"OP-A": b"ka", "OP-B": b"kb"}
DR = {"A1": "OP-A", "A2": "OP-A", "B1": "OP-B"}
GK = b"gk"

def mk(**kw):
    co = Coordinator(CoordConfig(**kw), HUBS, OPS, DR, GK)
    cl = {o: OperatorClient(o, k, co.handle) for o, k in OPS.items()}
    return co, cl

def tel(cl, d, t, pos, b, s="mission"):
    return cl.telemetry(d, t, pos, b, s)


class TestAuth(unittest.TestCase):
    def test_bad_signature_rejected(self):
        co, cl = mk()
        env = {"operator": "OP-A", "body": {"drone": "A1", "t": 0, "pos": [0, 0], "batt": .5, "state": "mission", "ts": 0, "seq": 1}, "sig": "00"}
        self.assertEqual(co.handle("/v1/telemetry", env, 0)["reason"], "bad_signature")

    def test_replay_rejected(self):
        co, cl = mk()
        c = cl["OP-A"]
        c.seq += 1
        body = {"drone": "A1", "t": 0, "pos": [0, 0], "batt": .5, "state": "mission", "ts": 0, "seq": c.seq}
        env = {"operator": "OP-A", "body": body, "sig": sign(c.key, body)}
        self.assertTrue(co.handle("/v1/telemetry", env, 0)["ok"])
        self.assertEqual(co.handle("/v1/telemetry", env, 0)["reason"], "replay_or_out_of_order")

    def test_clock_skew_rejected(self):
        co, cl = mk()
        c = cl["OP-A"]; c.seq += 1
        body = {"drone": "A1", "t": 0, "pos": [0, 0], "batt": .5, "state": "mission", "ts": 0, "seq": c.seq}
        r = co.handle("/v1/telemetry", {"operator": "OP-A", "body": body, "sig": sign(c.key, body)}, 500)
        self.assertEqual(r["reason"], "timestamp_skew")

    def test_cannot_act_for_other_operators_drone(self):
        co, cl = mk()
        self.assertEqual(tel(cl["OP-A"], "B1", 0, (0, 0), .5)["reason"], "forbidden")

    def test_revoked_operator(self):
        co, cl = mk(); co.auth.revoked.add("OP-A")
        self.assertEqual(tel(cl["OP-A"], "A1", 0, (0, 0), .5)["reason"], "operator_revoked")


class TestTelemetryPlausibility(unittest.TestCase):
    def test_battery_spoof_drop_and_rise_rejected_and_strikes_demote(self):
        co, cl = mk()
        a = cl["OP-A"]
        self.assertTrue(tel(a, "A1", 0, (100, 100), .8)["ok"])
        self.assertEqual(tel(a, "A1", 5, (100, 100), .1)["reason"], "implausible_battery_drop")
        self.assertEqual(tel(a, "A1", 6, (100, 100), .95)["reason"], "implausible_battery_rise")
        tel(a, "A1", 7, (100, 100), .1)
        self.assertFalse(co.trusted("A1"))

    def test_rise_allowed_while_charging(self):
        co, cl = mk(); a = cl["OP-A"]
        tel(a, "A1", 0, (1250, 1250), .3, "waiting")
        self.assertTrue(tel(a, "A1", 5, (1250, 1250), .31, "charging")["ok"])

    def test_position_jump_rejected(self):
        co, cl = mk(); a = cl["OP-A"]
        tel(a, "A1", 0, (0, 0), .8)
        self.assertEqual(tel(a, "A1", 1, (4000, 4000), .8)["reason"], "implausible_position_jump")

    def test_untrusted_drone_loses_emergency_priority_but_is_still_routed_to_landing(self):
        co, cl = mk(); a = cl["OP-A"]
        for i in range(4): tel(a, "A1", i, (0, 0), .8 if i == 0 else 0.99)   # 3 rejected samples = 3 strikes
        self.assertFalse(co.trusted("A1"))
        co.tel["A1"] = {"t": 10, "pos": (1300, 1250), "batt": 0.06, "state": "mission"}
        r = a.reserve("A1", 11)
        self.assertEqual(r["decision"], "go_now"); self.assertFalse(r["emergency"])


class TestReservations(unittest.TestCase):
    def setup_fleet(self, n=12):
        drones = {f"D{i}": "OP-A" for i in range(n)}
        co = Coordinator(CoordConfig(pads_per_hub=2), {"H0": (1250, 1250)}, OPS, drones, GK)
        return co, OperatorClient("OP-A", OPS["OP-A"], co.handle)

    def test_projected_starts_respect_pad_capacity(self):
        co, a = self.setup_fleet()
        for i in range(12):
            a.telemetry(f"D{i}", 0, (1250 + 200 * i % 600, 1250), .22, "mission")
        res = [a.reserve(f"D{i}", 1) for i in range(12)]
        starts = sorted(r["promised_start"] for r in res if r.get("decision") == "book")
        self.assertTrue(len(starts) >= 4)
        # with 2 pads and ~395 s charge, no instant has >2 overlapping planned charges
        _, iv, _ = co._schedule("H0", 1)
        for t in np.linspace(0, 6000, 400):
            self.assertLessEqual(sum(1 for s, e in iv if s <= t < e), 2)

    def test_idempotent_request(self):
        co, a = self.setup_fleet(2)
        a.telemetry("D0", 0, (1300, 1250), .25, "mission")
        r1 = a.reserve("D0", 1); r2 = a.reserve("D0", 2)
        self.assertEqual(r2["decision"], "existing"); self.assertEqual(len(co.res), 1)

    def test_emergency_goes_nearest_no_booking_delay(self):
        co, a = self.setup_fleet(2)
        a.telemetry("D0", 0, (1300, 1250), .07, "mission")
        r = a.reserve("D0", 1)
        self.assertEqual((r["decision"], r["emergency"], r["promised_start"]), ("go_now", True, None))

    def test_stale_telemetry_rejected(self):
        co, a = self.setup_fleet(2)
        a.telemetry("D0", 0, (1300, 1250), .25, "mission")
        self.assertEqual(a.reserve("D0", 100)["reason"], "stale_telemetry")

    def test_rate_limit_and_quota(self):
        drones = {f"D{i}": "OP-A" for i in range(5)}
        co = Coordinator(CoordConfig(max_active_res_per_operator=2), HUBS, OPS, drones, GK)
        a = OperatorClient("OP-A", OPS["OP-A"], co.handle)
        for i in range(5): a.telemetry(f"D{i}", 0, (1300, 1300), .25, "mission")
        out = [a.reserve(f"D{i}", 1).get("reason") for i in range(5)]
        self.assertEqual(out.count("operator_quota"), 3)          # Sybil/flooding: quota binds
        co2, cl2 = mk(); a2 = cl2["OP-A"]
        a2.telemetry("A1", 0, (1300, 1300), .25, "mission")
        a2.reserve("A1", 0.5)
        reasons = []
        for k in range(6):
            co2.res_of.pop("A1", None)
            reasons.append(a2.reserve("A1", 0.6 + k * 0.01).get("reason"))
        self.assertIn("rate_limited", reasons)

    def test_noshow_released_and_logged(self):
        co, a = self.setup_fleet(2)
        a.telemetry("D0", 0, (1300, 1250), .25, "mission")
        r = a.reserve("D0", 1)
        co.tick(r["promised_start"] + co.cfg.noshow_grace_s + 1)
        self.assertNotIn("D0", co.res_of)
        self.assertTrue(any(e["kind"] == "commitment_exception" and e["data"]["reason"] == "no_show" for e in co.log.entries))

    def test_admission_control_defers_when_projected_wait_too_long(self):
        drones = {f"D{i}": "OP-A" for i in range(40)}
        co = Coordinator(CoordConfig(pads_per_hub=1, max_projected_wait_s=100), {"H0": (1250, 1250)}, OPS, drones, GK)
        a = OperatorClient("OP-A", OPS["OP-A"], co.handle)
        for i in range(40): a.telemetry(f"D{i}", 0, (1300, 1250), .45, "mission")
        decisions = [a.reserve(f"D{i}", 1 + i * 0.001)["decision"] for i in range(40)]
        self.assertIn("defer", decisions)

    def test_capacity_fault_revises_commitments_with_reason(self):
        drones = {f"D{i}": "OP-A" for i in range(6)}
        co = Coordinator(CoordConfig(pads_per_hub=3), {"H0": (1250, 1250)}, OPS, drones, GK)
        a = OperatorClient("OP-A", OPS["OP-A"], co.handle)
        for i in range(6): a.telemetry(f"D{i}", 0, (1300, 1250), .2, "mission")
        for i in range(6): a.reserve(f"D{i}", 1 + i * 0.01)
        before = {rid: r["promised_start"] for rid, r in co.res.items()}
        co.set_hub_capacity("H0", 1, 2, "pad_fault")
        self.assertGreater(co.counters["revisions"], 0)
        self.assertTrue(any(co.res[k]["promised_start"] > v for k, v in before.items()))
        self.assertTrue(any(e["data"].get("reason") == "pad_fault" for e in co.log.entries if e["kind"] == "commitment_exception"))


class TestGuidanceAndAudit(unittest.TestCase):
    def test_guidance_signed_chained_and_tamper_evident(self):
        co, cl = mk()
        m1 = co.publish_guidance(0); m2 = co.publish_guidance(60)
        self.assertTrue(verify_guidance(m1, GK)); self.assertEqual(m2["prev"], m1["hash"])
        forged = copy.deepcopy(m2); forged["hubs"]["H0"]["slots"][0]["free"] = 99
        self.assertFalse(verify_guidance(forged, GK))

    def test_equivocation_detected(self):
        co, _ = mk()
        m = co.publish_guidance(0)
        m_other = copy.deepcopy(m); m_other["hubs"]["H0"]["slots"][0]["free"] = 0
        self.assertEqual(detect_equivocation([m, m_other]), [m["version"]])

    def test_audit_chain_detects_edit(self):
        co, cl = mk(); tel(cl["OP-A"], "A1", 0, (1300, 1250), .2); cl["OP-A"].reserve("A1", 1)
        co.publish_guidance(2)
        ok, _ = AuditLog.verify(co.log.entries); self.assertTrue(ok)
        ents = copy.deepcopy(co.log.entries); ents[0]["data"]["hub"] = "H1" if "hub" in ents[0]["data"] else "x"
        ents[0]["data"]["tamper"] = 1
        self.assertFalse(AuditLog.verify(ents)[0])

    def test_recovery_after_restart_restores_reservations(self):
        co, cl = mk(); a = cl["OP-A"]
        tel(a, "A1", 0, (1300, 1250), .25); tel(a, "A2", 0, (1300, 1300), .25)
        a.reserve("A1", 1); a.reserve("A2", 1.1); a.arrived("A1", 50)
        co2 = Coordinator.recover(co.log.entries, co.cfg, HUBS, OPS, DR, GK)
        self.assertEqual({k: (v["hub"], v["status"], v["promised_start"]) for k, v in co.res.items()},
                         {k: (v["hub"], v["status"], v["promised_start"]) for k, v in co2.res.items()})

    def test_recovery_refuses_corrupt_log(self):
        co, cl = mk(); tel(cl["OP-A"], "A1", 0, (1300, 1250), .25); cl["OP-A"].reserve("A1", 1)
        ents = copy.deepcopy(co.log.entries); ents[-1]["data"]["hub"] = "H1"
        with self.assertRaises(ValueError):
            Coordinator.recover(ents, co.cfg, HUBS, OPS, DR, GK)


class TestShadowMode(unittest.TestCase):
    def test_shadow_never_commits_reservations_and_reports(self):
        co, cl = mk(mode="shadow"); a = cl["OP-A"]
        tel(a, "A1", 0, (1300, 1250), .25)
        r = a.reserve("A1", 1)
        self.assertEqual(r["decision"], "shadow_recorded"); self.assertEqual(len(co.res), 0)
        a.call("/v1/dispatched", {"drone": "A1", "hub": "H1"}, 2)      # operator chose another hub
        a.arrived("A1", 300); a.charging_started("A1", 400)
        rep = co.shadow_report()
        self.assertEqual(rep["n"], 1); self.assertEqual(rep["hub_agreement"], 0.0)
        self.assertAlmostEqual(rep["mean_actual_wait_s"], 100.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
