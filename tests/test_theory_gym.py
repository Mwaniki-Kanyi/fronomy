import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fronomy.sim import SwarmEconEnv
from fronomy.theory import (congestion_gap, trajectory_volatility, commitment_penalty, coordinator_loss,
                            liquidity_sensitivity, collision_barrier, drone_reward)


class TestLosses(unittest.TestCase):
    def test_terms(self):
        self.assertEqual(congestion_gap([1, 2], [0, 0]), 5.0)
        self.assertEqual(trajectory_volatility([3, 4]), 25.0)
        self.assertEqual(commitment_penalty([2, 2], [1, 3]), 2.0)

    def test_discounted_loss_by_hand(self):
        L = coordinator_loss([[1.0], [2.0]], [0.0], [[1.0], [0.0]], [[2.0], [2.0]], [[1.0], [2.0]], lam1=2.0, lam2=3.0, beta=0.5)
        # k=0: 1 + 2*1 + 3*1 = 6 ; k=1: 0.5*(4 + 0 + 0) = 2
        self.assertAlmostEqual(L, 8.0)

    def test_phi_regimes(self):
        phi, h2m = liquidity_sensitivity([0.5, 0.2, 0.1], 0.2, 1.0)
        self.assertEqual(phi.tolist(), [1.0, 0.0, 0.0]); self.assertEqual(h2m.tolist(), [False, True, True])

    def test_reward_hand_to_mouth_ignores_toll_but_accrues_debt(self):
        r_s, d_s = drone_reward(1.0, [[0, 0]], 0.1, [0.9], [3.0], [100.0])
        r_h, d_h = drone_reward(1.0, [[0, 0]], 0.1, [0.1], [3.0], [100.0])
        self.assertAlmostEqual(float(r_s[0]), -2.0); self.assertAlmostEqual(float(r_h[0]), 1.0)
        self.assertEqual(float(d_s[0]), 0.0); self.assertEqual(float(d_h[0]), 3.0)

    def test_barrier(self):
        self.assertEqual(float(collision_barrier(20.0)), 0.0)
        self.assertGreater(float(collision_barrier(2.0)), float(collision_barrier(6.0)))


class TestGymEnv(unittest.TestCase):
    def test_obs_layout_and_determinism(self):
        e1, e2 = SwarmEconEnv(seed=5), SwarmEconEnv(seed=5)
        o1 = e1.reset(); self.assertEqual(o1.shape, (100, 4 + 4 * 10))
        np.testing.assert_array_equal(o1, e2.reset())
        a = np.ones((100, 2)); g = np.ones((4, 10))
        np.testing.assert_array_equal(e1.step(a, g)[0], e2.step(a, g)[0])

    def test_norm_limits_not_per_axis(self):
        e = SwarmEconEnv(seed=1)
        for _ in range(30):
            e.step(np.full((100, 2), 10.0), np.ones((4, 10)))                  # diagonal push
        self.assertLessEqual(np.linalg.norm(e.vel, axis=1).max(), e.p["v_max"] + 1e-9)

    def test_accel_is_limited(self):
        e = SwarmEconEnv(seed=1); e.step(np.full((100, 2), 50.0), np.ones((4, 10)))
        self.assertLessEqual(np.linalg.norm(e.vel, axis=1).max(), e.p["a_max"] * e.dt + 1e-9)

    def test_crash_is_latched_and_penalised_once(self):
        e = SwarmEconEnv(n_drones=100, seed=2)
        e.battery[:] = 1e-9; e.pos[:] = 2500; 
        _, r1, _, c1 = e.step(np.zeros((100, 2)), np.ones((4, 10)))
        _, r2, _, c2 = e.step(np.zeros((100, 2)), np.ones((4, 10)))
        self.assertEqual(c1, 100); self.assertEqual(c2, 0)
        self.assertTrue((r1 <= -100.0 + 1e-9).all()); self.assertTrue((r2 > -100.0).all())

    def test_commitment_term_matches_chat_formula(self):
        e = SwarmEconEnv(seed=3); e.pos[:] = 0.0; e.battery[:] = 0.9
        g1 = np.ones((4, 10)); e.step(np.zeros((100, 2)), g1)
        g2 = g1.copy(); g2[:, :-1] += 1.0                                       # 4 hubs x 9 overlapping slots, each off by 1
        _, _, cr, _ = e.step(np.zeros((100, 2)), g2)
        self.assertAlmostEqual(cr, -(0.0 + 2.5 * 36.0))

    def test_congestion_term_matches_chat_formula(self):
        e = SwarmEconEnv(seed=3); e.battery[:] = 0.9
        e.pos[:8] = e.hubs[0]; e.pos[8:] = 0.0                                   # 8 drones at hub 0, capacity 5 -> overflow 3
        _, _, cr, _ = e.step(np.zeros((100, 2)), np.ones((4, 10)))
        self.assertAlmostEqual(cr, -9.0)

    def test_bad_action_shapes_rejected(self):
        e = SwarmEconEnv(seed=1)
        with self.assertRaises(ValueError): e.step(np.zeros((3, 2)), np.ones((4, 10)))
        with self.assertRaises(ValueError): e.step(np.zeros((100, 2)), np.ones((4, 9)))
        with self.assertRaises(ValueError): e.step(np.full((100, 2), np.nan), np.ones((4, 10)))


if __name__ == "__main__":
    unittest.main()
