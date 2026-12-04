import copy
import http.client
import json
import os
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fronomy.coord import AuditLog, CoordConfig, Coordinator, OperatorClient, sign
from fronomy.coord.server import MAX_BODY_BYTES, create_server
from fronomy.coord.simadapter import CoordinatorPolicy
from fronomy.sim import ChargingHubEnv, Config

HUBS = {"H0": (1250, 1250), "H1": (3750, 3750)}
OPS = {"OP-A": b"ka", "OP-B": b"kb"}
DR = {"A1": "OP-A", "A2": "OP-A", "B1": "OP-B"}
GK = b"gk"
PAD = b"pad"


def mk(**kw):
    co = Coordinator(CoordConfig(**kw), HUBS, OPS, DR, GK, pad_key=PAD)
    cl = {o: OperatorClient(o, k, co.handle) for o, k in OPS.items()}
    return co, cl


class TestLifecycleAndExploits(unittest.TestCase):
    def test_duplicate_charging_started_rejected_and_preserves_toll_start(self):
        co, cl = mk()
        a = cl["OP-A"]
        a.telemetry("A1", 0, (1300, 1250), 0.30, "mission")
        a.reserve("A1", 1)
        a.arrived("A1", 30)
        self.assertTrue(a.charging_started("A1", 40)["ok"])
        bal_before = co.ledger.bal["OP-A"]
        # Malicious attempt to reset actual_start right before charging_done
        r_dup = a.charging_started("A1", 339)
        self.assertFalse(r_dup["ok"])
        self.assertEqual(r_dup["reason"], "invalid_state")
        self.assertEqual(co.res[co.res_of["A1"]]["actual_start"], 40)
        self.assertTrue(a.charging_done("A1", 340)["ok"])
        # Toll should reflect 300s (5 minutes), not 1s
        self.assertLess(co.ledger.bal["OP-A"], bal_before - 4.0)

    def test_charging_done_before_charging_rejected_and_escrow_not_trapped(self):
        co, cl = mk()
        a = cl["OP-A"]
        a.telemetry("A1", 0, (1300, 1250), 0.30, "mission")
        a.reserve("A1", 1)
        r = a.charging_done("A1", 2)
        self.assertFalse(r["ok"])
        self.assertEqual(r["reason"], "invalid_state")
        self.assertIn("A1", co.res_of)
        self.assertIn(co.res[co.res_of["A1"]]["status"], ("BOOKED", "ENROUTE"))

    def test_arrived_while_charging_rejected(self):
        co, cl = mk()
        a = cl["OP-A"]
        a.telemetry("A1", 0, (1300, 1250), 0.30, "mission")
        a.reserve("A1", 1)
        a.arrived("A1", 20)
        a.charging_started("A1", 30)
        r = a.arrived("A1", 40)
        self.assertFalse(r["ok"])
        self.assertEqual(r["reason"], "invalid_state")
        self.assertEqual(co.res[co.res_of["A1"]]["status"], "CHARGING")


class TestFullRecovery(unittest.TestCase):
    def test_recovery_preserves_guidance_chain_strikes_and_equivocation_claims(self):
        co, cl = mk()
        a = cl["OP-A"]
        # Trigger 3 strikes -> A1 becomes untrusted
        a.telemetry("A1", 0, (0, 0), 0.80, "mission")
        for t in (1, 2, 3):
            a.telemetry("A1", t, (0, 0), 0.99, "mission")
        self.assertFalse(co.trusted("A1"))

        # Publish guidance and record an equivocation rebate
        m1 = co.publish_guidance(10)
        other = copy.deepcopy(m1)
        other["hubs"]["H0"]["slots"][0]["price"] = 7.5
        from fronomy.coord.coordinator import _msg_hash
        other["hash"] = _msg_hash(other)
        other["sig"] = sign(GK, {k: v for k, v in other.items() if k != "sig"})
        self.assertTrue(a.equivocation_claim(m1, other, 11)["ok"])

        co2 = Coordinator.recover(co.log.entries, co.cfg, HUBS, OPS, DR, GK, pad_key=PAD)
        # 1. Untrusted status persists
        self.assertFalse(co2.trusted("A1"))
        # 2. Equivocation claim cannot be replayed
        self.assertEqual(co2.claim_equivocation("OP-A", m1, other, 12)["reason"], "already_rebated")
        # 3. Guidance version increments and prev chains from pre-restart hash
        m2 = co2.publish_guidance(70)
        self.assertEqual(m2["version"], 2)
        self.assertEqual(m2["prev"], m1["hash"])


class TestZeroPadAndInputValidation(unittest.TestCase):
    def test_zero_pad_hub_does_not_crash_and_routes_to_healthy_hub(self):
        co, cl = mk()
        a = cl["OP-A"]
        co.set_hub_capacity("H0", 0, 0, "all_pads_faulted")
        a.telemetry("A1", 0, (1250, 1250), 0.30, "mission")
        r = a.reserve("A1", 1)
        self.assertTrue(r["ok"])
        self.assertEqual(r["hub"], "H1")
        # Even if all hubs have 0 pads, recommend/reserve degrades without crashing
        co.set_hub_capacity("H1", 0, 2, "all_pads_faulted")
        a.telemetry("A2", 2, (1250, 1250), 0.30, "mission")
        r2 = a.reserve("A2", 3)
        self.assertTrue(r2["ok"])
        self.assertEqual(r2["decision"], "go_now")

    def test_malformed_requests_rejected_cleanly(self):
        co, cl = mk()
        a = cl["OP-A"]
        self.assertEqual(co.handle("/v1/telemetry", ["bad"], 0)["reason"], "bad_request")
        self.assertEqual(co.handle("/v1/telemetry", {"operator": "OP-A", "body": "bad", "sig": "00"}, 0)["reason"], "bad_body")
        # Boolean seq rejected
        body_bool_seq = {"drone": "A1", "t": 0, "pos": [0, 0], "batt": 0.5, "state": "mission", "ts": 0, "seq": True}
        r = co.handle("/v1/telemetry", {"operator": "OP-A", "body": body_bool_seq, "sig": sign(OPS["OP-A"], body_bool_seq)}, 0)
        self.assertEqual(r["reason"], "replay_or_out_of_order")
        # Non-2D position rejected cleanly
        self.assertEqual(a.call("/v1/telemetry", {"drone": "A1", "t": 0, "pos": [10], "batt": 0.5, "state": "mission"}, 0)["reason"], "malformed")
        # Unknown hub rejected cleanly
        self.assertEqual(a.call("/v1/dispatched", {"drone": "A1", "hub": "H99"}, 0)["reason"], "unknown_hub")
        # Malformed equivocation claim rejected cleanly
        self.assertEqual(a.equivocation_claim({"bad": 1}, {"bad": 2}, 0)["reason"], "not_equivocation")


class TestLostContactAndPriority(unittest.TestCase):
    def test_lost_contact_arrived_drone_cleaned_up(self):
        co, cl = mk()
        a = cl["OP-A"]
        a.telemetry("A1", 0, (1250, 1250), 0.25, "mission")
        a.reserve("A1", 1)
        a.arrived("A1", 10)
        # No telemetry updates; after noshow_grace_s + 1, reservation is cancelled
        co.tick(10 + co.cfg.noshow_grace_s + 1)
        self.assertNotIn("A1", co.res_of)
        self.assertTrue(any(e["data"].get("reason") == "lost_contact" for e in co.log.entries if e["kind"] == "commitment_exception"))

    def test_arrived_low_batt_smoother_beats_higher_batt_h2m(self):
        co, cl = mk()
        a = cl["OP-A"]
        a.telemetry("A1", 0, (1250, 1250), 0.25, "mission")
        a.reserve("A1", 1)
        a.arrived("A1", 10)
        # A1 drains plausibly down to 0.11 while waiting (0.14 drop over 360s)
        a.telemetry("A1", 360, (1250, 1250), 0.11, "waiting")
        # A2 books as h2m with 0.19
        a.telemetry("A2", 360, (1250, 1250), 0.19, "mission")
        a.reserve("A2", 361)
        a.arrived("A2", 362)
        order = co.priority_order(["A2", "A1"], 362)
        self.assertEqual(order[0], 1)  # A1 (0.11) ahead of A2 (0.19)


class TestShadowAdapterEndToEnd(unittest.TestCase):
    def test_shadow_mode_runs_and_populates_shadow_report(self):
        pol = CoordinatorPolicy({"mode": "shadow"})
        m = ChargingHubEnv(Config(horizon_s=900, n_drones=30), pol, 1).run()
        self.assertEqual(m["energy_failures"], 0)
        self.assertGreater(len(pol.coord.res), 0)  # observed reservations only
        self.assertTrue(all(r["regime"] == "observed" for r in pol.coord.res.values()))
        rep = pol.coord.shadow_report()
        self.assertGreater(rep["n"], 0)
        self.assertTrue(0.0 <= rep["hub_agreement"] <= 1.0)


class TestHTTPServer(unittest.TestCase):
    def test_server_endpoints_and_disk_recovery(self):
        with tempfile.TemporaryDirectory() as td:
            log_path = os.path.join(td, "audit.jsonl")
            srv = create_server("127.0.0.1", 0, mode="live", log_path=log_path)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                def req(method, path, body=None, headers=None):
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    try:
                        conn.request(method, path, body=body, headers=headers or {})
                        resp = conn.getresponse()
                        return resp.status, resp.read()
                    finally:
                        conn.close()

                st, raw = req("GET", "/health")
                self.assertEqual(st, 200)
                self.assertTrue(json.loads(raw)["ok"])

                st, raw = req("GET", "/")
                self.assertEqual(st, 200)
                self.assertIn(b"Forward guidance price curve", raw)

                # Signed telemetry + reserve over HTTP
                import time as _time
                now = _time.time()
                body1 = {"drone": "D000", "t": now, "pos": [1250.0, 1250.0], "batt": 0.25, "state": "mission", "ts": now, "seq": 1}
                env1 = {"operator": "OP-A", "body": body1, "sig": sign(b"key-A-demo-only", body1)}
                st, raw = req("POST", "/v1/telemetry", json.dumps(env1).encode())
                self.assertEqual(st, 200)
                self.assertTrue(json.loads(raw)["ok"])

                body2 = {"drone": "D000", "ts": now, "seq": 2}
                env2 = {"operator": "OP-A", "body": body2, "sig": sign(b"key-A-demo-only", body2)}
                st, raw = req("POST", "/v1/reserve", json.dumps(env2).encode())
                self.assertEqual(st, 200)
                self.assertEqual(json.loads(raw)["decision"], "book")

                st, raw = req("GET", "/v1/audit/verify")
                self.assertEqual(st, 200)
                av = json.loads(raw)
                self.assertTrue(av["ok"])
                self.assertGreater(av["entries"], 0)

                # Bad JSON -> 400
                st, _ = req("POST", "/v1/telemetry", b"{not-json")
                self.assertEqual(st, 400)

                # Oversized Content-Length -> 413
                st, _ = req("POST", "/v1/telemetry", b"{}", {"Content-Length": str(MAX_BODY_BYTES + 1)})
                self.assertEqual(st, 413)
            finally:
                srv.shutdown()
                srv.server_close()

            # Restart server from persisted audit log
            srv2 = create_server("127.0.0.1", 0, mode="live", log_path=log_path)
            try:
                self.assertIn("D000", srv2.coordinator.res_of)
            finally:
                srv2.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
