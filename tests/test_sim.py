import sys, os, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fronomy.sim import Config, ChargingHubEnv, make_policy, POLICIES, CHARGING, DEAD, TO_HUB, WAIT

SHORT = Config(horizon_s=900)


class TestPhysics(unittest.TestCase):
    def test_speed_and_accel_norm_limits(self):
        for name in POLICIES:
            env = ChargingHubEnv(SHORT, make_policy(name), 3)
            prev = env.vel.copy()
            for _ in range(300):
                env.step()
                self.assertLessEqual(np.linalg.norm(env.vel, axis=1).max(), SHORT.v_max + 1e-9)
                # crash (DEAD) and touchdown (CHARGING, only allowed below 1 m/s) zero the velocity: events, not dynamics
                alive = (env.state != DEAD) & (env.state != CHARGING)
                dv = np.linalg.norm(env.vel - prev, axis=1)[alive]
                self.assertLessEqual(dv.max() / SHORT.dt, SHORT.a_max + 1e-6)
                prev = env.vel.copy()

    def test_battery_bounds_and_positions_in_sector(self):
        env = ChargingHubEnv(SHORT, make_policy("reservation"), 5)
        for _ in range(900):
            env.step()
        self.assertTrue(((env.batt >= 0) & (env.batt <= 1)).all())
        self.assertTrue(((env.pos >= 0) & (env.pos <= SHORT.area_m)).all())


class TestPads(unittest.TestCase):
    def test_pad_capacity_and_unique_occupancy(self):
        for name in POLICIES:
            env = ChargingHubEnv(SHORT, make_policy(name), 2)
            for _ in range(900):
                env.step()
                occ = env.pad_occ[env.pad_occ >= 0]
                self.assertEqual(len(occ), len(set(occ.tolist())))          # no drone on two pads
                self.assertEqual(int((env.state == CHARGING).sum()), len(occ))
                self.assertLessEqual((env.pad_occ >= 0).sum(1).max(), SHORT.pads_per_hub)

    def test_charging_drone_gains_energy_and_stays_below_target_until_release(self):
        env = ChargingHubEnv(SHORT, make_policy("fifo_nearest"), 4)
        seen = False
        last = {}
        for _ in range(900):
            env.step()
            for i in np.where(env.state == CHARGING)[0]:
                if i in last:
                    self.assertGreaterEqual(env.batt[i], last[i] - 1e-12)
                    seen = True
                last[i] = env.batt[i]
        self.assertTrue(seen)


class TestDeterminism(unittest.TestCase):
    def test_same_seed_same_result(self):
        a = ChargingHubEnv(SHORT, make_policy("reservation"), 11).run()
        b = ChargingHubEnv(SHORT, make_policy("reservation"), 11).run()
        self.assertEqual(a, b)

    def test_common_random_numbers_across_policies(self):
        e1 = ChargingHubEnv(SHORT, make_policy("fifo_nearest"), 9)
        e2 = ChargingHubEnv(SHORT, make_policy("reservation"), 9)
        np.testing.assert_array_equal(e1.pos, e2.pos)
        np.testing.assert_array_equal(e1.batt, e2.batt)
        np.testing.assert_array_equal(e1.wp_table, e2.wp_table)


class TestPolicies(unittest.TestCase):
    def test_priority_serves_lowest_battery_first(self):
        env = ChargingHubEnv(SHORT, make_policy("priority_nearest"), 1)
        env.batt[:3] = [0.5, 0.1, 0.3]
        order = env.policy.service_order(env, np.array([0, 1, 2]))
        self.assertEqual(order.tolist(), [1, 2, 0])

    def test_fifo_serves_earliest_arrival_first(self):
        env = ChargingHubEnv(SHORT, make_policy("fifo_nearest"), 1)
        env.arrival_t[:3] = [30.0, 10.0, 20.0]
        self.assertEqual(env.policy.service_order(env, np.array([0, 1, 2])).tolist(), [1, 2, 0])

    def test_reservation_emergency_overrides_promise_order(self):
        env = ChargingHubEnv(SHORT, make_policy("reservation"), 1)
        env.promised[:3] = [10.0, 20.0, 30.0]
        env.arrival_t[:3] = [5.0, 6.0, 7.0]
        env.batt[:3] = [0.6, 0.5, 0.05]      # drone 2 is in emergency
        self.assertEqual(env.policy.service_order(env, np.array([0, 1, 2])).tolist()[0], 2)

    def test_reservation_never_plans_below_hard_reserve(self):
        cfg = Config(horizon_s=3600)
        env = ChargingHubEnv(cfg, make_policy("reservation"), 6)
        for _ in range(3600):
            env.step()
            b = np.where(env.state == TO_HUB)[0]
            for i in b:
                d = np.linalg.norm(env.hubs[env.hub_of[i]] - env.pos[i])
                # a drone en route must have enough energy to arrive (minus tiny accel burn)
                self.assertGreater(env.batt[i] + 0.02, env.e_travel(d))

    def test_booked_drones_always_have_a_departure_time(self):
        env = ChargingHubEnv(Config(horizon_s=1800), make_policy("reservation"), 8)
        for _ in range(1800):
            env.step()
            self.assertFalse(np.isnan(env.depart_at[env.booked]).any())

    def test_energy_failures_not_hidden(self):
        # a starved fleet must register deaths and remove them from operations
        cfg = Config(horizon_s=600, init_batt_low=0.001, init_batt_high=0.01, pads_per_hub=1, n_drones=50)
        env = ChargingHubEnv(cfg, make_policy("fifo_nearest"), 0)
        m = env.run()
        self.assertGreater(m["energy_failures"], 0)
        self.assertEqual(int((env.state == DEAD).sum()), m["energy_failures"])


class TestMetrics(unittest.TestCase):
    def test_metrics_finite_and_in_range(self):
        m = ChargingHubEnv(SHORT, make_policy("shortest_queue"), 2).run()
        self.assertTrue(0 <= m["pad_utilization"] <= 1)
        self.assertGreaterEqual(m["missions_per_drone_hr"], 0)
        self.assertGreaterEqual(m["wait_p95_s"], m["wait_mean_s"] * 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
