import copy, os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fronomy.coord import CoordConfig, Coordinator, OperatorClient, AuditLog
from fronomy.coord.pricing import PriceConfig, ForwardCurve, congestion_price, merkle_root
from fronomy.coord.security import attest, device_key, sign
from fronomy.sim import Config, ChargingHubEnv, make_policy

HUBS = {"H0": (1250, 1250), "H1": (3750, 3750)}
OPS = {"OP-A": b"ka", "OP-B": b"kb"}
PAD = b"pad"
GK = b"gk"


def world(n=8, **kw):
    drones = {f"D{i}": ("OP-A" if i % 2 == 0 else "OP-B") for i in range(n)}
    co = Coordinator(CoordConfig(**kw), HUBS, OPS, drones, GK, pad_key=PAD)
    cl = {o: OperatorClient(o, k, co.handle) for o, k in OPS.items()}
    pad = OperatorClient("PAD", PAD, co.handle)
    return co, cl, pad


class TestPricing(unittest.TestCase):
    def test_price_monotone_and_capped(self):
        pc = PriceConfig()
        xs = [congestion_price(u, pc) for u in np.linspace(0, 3, 31)]
        self.assertEqual(xs[0], pc.p_base)
        self.assertTrue(all(b >= a for a, b in zip(xs, xs[1:])))
        self.assertEqual(max(xs), pc.price_cap)

    def test_locked_slot_price_is_binding_and_unlocked_moves_by_at_most_max_step(self):
        pc = PriceConfig(max_step=0.25); fc = ForwardCurve(pc)
        fc.refresh("H", 10, [1.0, 1.0, 1.0])
        fc.lock("H", 11)
        out = fc.refresh("H", 10, [5.0, 5.0, 1.0])
        self.assertEqual(out[0], 1.25)          # inertia
        self.assertEqual(out[1], 1.0)           # locked: binding
        self.assertAlmostEqual(fc.penalty_total, 0.25 ** 2)

    def test_structural_shock_overrides_promises(self):
        fc = ForwardCurve(PriceConfig()); fc.refresh("H", 0, [1.0]); fc.lock("H", 0)
        self.assertEqual(fc.refresh("H", 0, [6.0], shock=True), [6.0])

    def test_commitment_penalty_zero_when_targets_stable(self):
        fc = ForwardCurve(PriceConfig()); fc.refresh("H", 0, [2.0, 2.0]); fc.refresh("H", 0, [2.0, 2.0])
        self.assertEqual(fc.penalty_total, 0.0)

    def test_merkle_root_changes_with_any_leaf(self):
        a = merkle_root([b"x", b"y", b"z"]); b = merkle_root([b"x", b"y", b"Z"])
        self.assertNotEqual(a, b); self.assertEqual(a, merkle_root([b"x", b"y", b"z"]))

    def test_guidance_carries_prices_and_merkle_root(self):
        co, _, _ = world()
        m = co.publish_guidance(100.0)
        self.assertEqual(len(m["hubs"]["H0"]["slots"]), co.cfg.horizon_slots)
        self.assertTrue(all("price" in s for s in m["hubs"]["H0"]["slots"]))
        self.assertEqual(len(m["merkle_root"]), 64)


class TestAttestationAndRegimes(unittest.TestCase):
    def test_attested_low_battery_is_hand_to_mouth_and_healthy_is_smoother(self):
        co, cl, _ = world()
        cl["OP-A"].telemetry("D0", 0, (1300, 1300), 0.15, "mission")
        cl["OP-A"].telemetry("D2", 0, (1300, 1300), 0.60, "mission")
        self.assertEqual(co.regime("D0"), "h2m"); self.assertEqual(co.regime("D2"), "smoother")

    def test_unattested_claim_gets_no_privilege(self):
        co, cl, _ = world()
        cl["OP-A"].telemetry("D0", 0, (1300, 1300), 0.15, "mission", attested=False)
        self.assertEqual(co.regime("D0"), "smoother")
        r = cl["OP-A"].reserve("D0", 1)
        self.assertEqual(r["tier"], 2)

    def test_forged_attestation_rejected_with_strike(self):
        co, cl, _ = world()
        c = cl["OP-A"]; c.seq += 1
        body = {"drone": "D0", "t": 0, "pos": [1300, 1300], "batt": 0.05, "state": "mission", "ts": 0, "seq": c.seq,
                "att": attest(device_key(b"WRONG", "D0"), "D0", 0, 0.05)}
        r = co.handle("/v1/telemetry", {"operator": "OP-A", "body": body, "sig": sign(c.key, body)}, 0)
        self.assertEqual(r["reason"], "bad_attestation"); self.assertEqual(co.strikes["D0"], 1)

    def test_attestation_binds_the_value(self):
        co, cl, _ = world()
        c = cl["OP-A"]; c.seq += 1
        att = attest(device_key(c.key, "D0"), "D0", 0, 0.60)              # honest reading 0.60 ...
        body = {"drone": "D0", "t": 0, "pos": [1300, 1300], "batt": 0.10, "state": "mission", "ts": 0, "seq": c.seq, "att": att}
        r = co.handle("/v1/telemetry", {"operator": "OP-A", "body": body, "sig": sign(c.key, body)}, 0)
        self.assertFalse(r["ok"])                                          # ... cannot be re-labelled 0.10


class TestEnergyModelCheck(unittest.TestCase):
    def test_gradual_fast_drain_is_caught_even_when_each_step_looks_plausible(self):
        co, cl, _ = world(); a = cl["OP-A"]
        d = co.cfg.drain_cruise_per_s
        a.telemetry("D0", 0, (1000, 1000), 0.90, "charging")
        results = []
        for k in range(1, 60):                                   # claims a 2.5x drain, 5 s apart
            results.append(a.telemetry("D0", 5 * k, (1000, 1000), 0.90 - 2.5 * d * 5 * k, "mission"))
        self.assertTrue(any(r.get("reason") == "inconsistent_with_energy_model" for r in results))
        self.assertFalse(co.trusted("D0"))
        self.assertTrue(co.tel["D0"]["overridden"]); self.assertFalse(co.tel["D0"]["attested"])
        self.assertAlmostEqual(co.tel["D0"]["batt"], 0.90 - co.cfg.model_drain_factor * d * co.tel["D0"]["t"], places=6)  # model, not claim
        self.assertEqual(co.regime("D0"), "smoother")                           # and with no privileges

    def test_honest_drain_up_to_the_physical_bound_passes(self):
        co, cl, _ = world(); a = cl["OP-A"]; d = co.cfg.drain_cruise_per_s
        a.telemetry("D0", 0, (1000, 1000), 0.90, "charging")
        ok = [a.telemetry("D0", 5 * k, (1000, 1000), 0.90 - 1.4 * d * 5 * k, "mission")["ok"] for k in range(1, 100)]
        self.assertTrue(all(ok))

    def test_check_can_be_disabled(self):
        co, cl, _ = world(energy_check=False); a = cl["OP-A"]; d = co.cfg.drain_cruise_per_s
        a.telemetry("D0", 0, (1000, 1000), 0.90, "charging")
        self.assertTrue(all(a.telemetry("D0", 5 * k, (1000, 1000), 0.90 - 1.4 * d * 5 * k, "mission")["ok"] for k in range(1, 30)))


class TestLedger(unittest.TestCase):
    def test_escrow_hold_release_and_toll(self):
        co, cl, pad = world(n=4, initial_balance=1000.0)
        a = cl["OP-A"]
        a.telemetry("D0", 0, (1300, 1300), 0.30, "mission")
        r = a.reserve("D0", 1)
        self.assertEqual(r["decision"], "book")
        self.assertLess(co.ledger.bal["OP-A"], 1000.0)                      # escrow held
        a.arrived("D0", 50); a.charging_started("D0", 60)
        self.assertAlmostEqual(co.ledger.bal["OP-A"], 1000.0)               # escrow released on show-up
        a.charging_done("D0", 60 + 300)
        self.assertLess(co.ledger.bal["OP-A"], 1000.0); self.assertGreater(co.ledger.totals["tolls"], 0)

    def test_no_show_burns_escrow(self):
        co, cl, _ = world(n=4, initial_balance=1000.0)
        a = cl["OP-A"]; a.telemetry("D0", 0, (1300, 1300), 0.30, "mission")
        r = a.reserve("D0", 1)
        co.tick(r["promised_start"] + co.cfg.noshow_grace_s + 1)
        self.assertGreater(co.ledger.totals["burned"], 0)

    def test_sybil_reservations_need_funds(self):
        co, cl, _ = world(n=4, initial_balance=0.0)
        cl["OP-A"].telemetry("D0", 0, (1300, 1300), 0.30, "mission")
        self.assertEqual(cl["OP-A"].reserve("D0", 1)["reason"], "insufficient_escrow")

    def test_token_conservation_through_a_full_session(self):
        co, cl, pad = world(n=4, initial_balance=500.0)
        total0 = co.ledger.conserved_total()
        a = cl["OP-A"]; a.telemetry("D0", 0, (1300, 1300), 0.30, "mission"); a.reserve("D0", 1)
        a.arrived("D0", 40); a.charging_started("D0", 50)
        pad.pad_report("H0", "D0", 0.09, 340); a.charging_done("D0", 350)
        self.assertAlmostEqual(co.ledger.conserved_total(), total0)

    def test_recovery_restores_balances(self):
        co, cl, _ = world(n=4, initial_balance=500.0)
        a = cl["OP-A"]; a.telemetry("D0", 0, (1300, 1300), 0.30, "mission"); a.reserve("D0", 1)
        co2 = Coordinator.recover(co.log.entries, co.cfg, HUBS, OPS, co.drone_op, GK, pad_key=PAD,
                                  balances={o: 500.0 for o in OPS})
        self.assertEqual(co.ledger.bal, co2.ledger.bal); self.assertEqual(co.ledger.escrow, co2.ledger.escrow)


class TestPriorityAndBumps(unittest.TestCase):
    def test_h2m_insertion_bumps_later_smoother_and_pays_compensation(self):
        drones = {f"D{i}": ("OP-A" if i < 4 else "OP-B") for i in range(8)}
        co = Coordinator(CoordConfig(pads_per_hub=1), {"H0": (1250, 1250)}, OPS, drones, GK, pad_key=PAD)
        a, b = OperatorClient("OP-A", OPS["OP-A"], co.handle), OperatorClient("OP-B", OPS["OP-B"], co.handle)
        for i in range(4):
            a.telemetry(f"D{i}", 0, (1300, 1250), 0.30, "mission"); a.reserve(f"D{i}", 1 + i * 0.01)
        b.telemetry("D4", 0, (1300, 1250), 0.17, "mission")
        before = {k: v["promised_start"] for k, v in co.res.items()}
        bal_b = co.ledger.bal["OP-B"]
        r = b.reserve("D4", 2)
        self.assertEqual(r["tier"], 1)
        self.assertGreater(co.counters["bumps"], 0)
        self.assertTrue(any(co.res[k]["promised_start"] > v for k, v in before.items()))
        self.assertLess(co.ledger.bal["OP-B"], bal_b)                        # claimant paid compensation
        self.assertGreater(co.ledger.totals["rebates"], 0)


class TestAudit(unittest.TestCase):
    def _session(self, delivered_kwh, claim=0.10):
        co, cl, pad = world(n=4, initial_balance=1000.0)
        a = cl["OP-A"]
        a.telemetry("D0", 0, (1300, 1300), claim, "mission")
        a.reserve("D0", 1); a.arrived("D0", 30); a.charging_started("D0", 40)
        pad.pad_report("H0", "D0", delivered_kwh, 300); a.charging_done("D0", 340)
        return co

    def test_honest_session_passes_audit(self):
        co = self._session((0.9 - 0.10) * 0.15)
        self.assertEqual(co.counters["audit_violations"], 0); self.assertEqual(co.ledger.totals["slashed"], 0)

    def test_false_low_battery_claim_is_slashed_10x_and_demoted(self):
        co = self._session((0.9 - 0.50) * 0.15)                               # truly at 0.50, claimed 0.10
        self.assertEqual(co.counters["audit_violations"], 1)
        toll = co.ledger.totals["tolls"]
        self.assertAlmostEqual(co.ledger.totals["slashed"], co.cfg.price.slash_multiple * toll)
        self.assertFalse(co.trusted("D0"))

    def test_small_lies_inside_tolerance_are_undetectable(self):
        co = self._session((0.9 - 0.15) * 0.15)                               # claimed 0.10, true 0.15
        self.assertEqual(co.counters["audit_violations"], 0)

    def test_only_pad_identity_may_file_pad_reports(self):
        co, cl, pad = world()
        r = cl["OP-A"].call("/v1/pad_report", {"hub": "H0", "drone": "D0", "energy_kwh": 0.0}, 0)
        self.assertEqual(r["reason"], "forbidden")


class TestEquivocation(unittest.TestCase):
    def test_conflicting_signed_messages_are_rebated_once(self):
        co, cl, _ = world(initial_balance=100.0)
        m = co.publish_guidance(0.0)
        other = copy.deepcopy(m); other["hubs"]["H0"]["slots"][0]["price"] = 7.0
        from fronomy.coord.coordinator import _msg_hash
        other["hash"] = _msg_hash(other); other["sig"] = sign(GK, {k: v for k, v in other.items() if k != "sig"})
        r = cl["OP-A"].equivocation_claim(m, other, 1)
        self.assertTrue(r["ok"]); self.assertEqual(co.ledger.bal["OP-A"], 100.0 + co.cfg.price.equivocation_rebate)
        self.assertEqual(cl["OP-A"].equivocation_claim(m, other, 2)["reason"], "already_rebated")

    def test_identical_or_forged_messages_not_rebated(self):
        co, cl, _ = world()
        m = co.publish_guidance(0.0)
        self.assertEqual(cl["OP-A"].equivocation_claim(m, copy.deepcopy(m), 1)["reason"], "not_equivocation")
        forged = copy.deepcopy(m); forged["hubs"]["H0"]["slots"][0]["price"] = 9.0
        self.assertEqual(cl["OP-A"].equivocation_claim(m, forged, 2)["reason"], "not_equivocation")


class TestSimAdditions(unittest.TestCase):
    def test_shield_reduces_close_passes(self):
        on = ChargingHubEnv(Config(horizon_s=1200, shield=True), make_policy("fifo_nearest"), 1).run()
        off = ChargingHubEnv(Config(horizon_s=1200, shield=False), make_policy("fifo_nearest"), 1).run()
        self.assertLess(on["conflict_pairs_per_hr"], off["conflict_pairs_per_hr"])

    def test_liars_claim_less_than_truth_and_honest_drones_do_not(self):
        env = ChargingHubEnv(Config(horizon_s=600, liar_fraction=0.2), make_policy("fifo_nearest"), 4)
        for _ in range(600): env.step()
        self.assertTrue(env.liar.any()); self.assertTrue((env.claimed_batt() <= env.batt + 1e-12).all())
        self.assertTrue(np.allclose(env.claimed_batt()[~env.liar], env.batt[~env.liar]))
        self.assertGreater((env.batt - env.claimed_batt())[env.liar].max(), 0.05)

    def test_pad_meter_reports_delivered_energy(self):
        env = ChargingHubEnv(Config(horizon_s=1500), make_policy("fifo_nearest"), 2)
        for _ in range(1500): env.step()
        self.assertTrue(env.pad_events)
        ev = env.pad_events[0]
        self.assertGreater(ev["energy_kwh"], 0.0); self.assertLessEqual(ev["energy_kwh"], env.cfg.capacity_kwh)


if __name__ == "__main__":
    unittest.main(verbosity=2)
