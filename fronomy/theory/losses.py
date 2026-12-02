"""The chat's mathematical formulation (s.2), as executable and tested functions.

Coordinator (Woodford-style loss, finite-horizon form):
    L = sum_k beta^k [ ||x_k - x*||^2  +  lam1 * ||du_k||^2  +  lam2 * ||pi_k - pi_hat_{k|k-1}||^2 ]
Drone (Hall-style regime-weighted reward):
    r = v_task - kappa * ||a||^2 - phi(b) * pi - Psi_col(d)
    phi(b) = phi_smooth if b > b_crit else 0   (hand-to-mouth: toll ignored, deferred debt accrues)

Interpretation note: the chat's LaTeX lost its +/- signs in export. Signs here follow the surrounding text:
costs (thrust, toll, collision barrier) reduce reward; the loss terms are all penalties.
These are definitions, not theorems: nothing here proves Lyapunov stability or a Nash bound (see docs/MATH.md).
"""
import numpy as np


def congestion_gap(x, x_star):
    """||x - x*||^2: deviation of hub/sector utilisation from target."""
    return float(np.sum((np.asarray(x, float) - np.asarray(x_star, float)) ** 2))


def trajectory_volatility(du):
    """||Delta u||^2: swarm-wide change in speed/heading commands (the 'menu cost' term)."""
    return float(np.sum(np.asarray(du, float) ** 2))


def commitment_penalty(pi_realized, pi_promised):
    """||pi_{t+k} - pi_hat_{t+k|t+k-1}||^2: squared gap between what was promised and what is charged."""
    return float(np.sum((np.asarray(pi_realized, float) - np.asarray(pi_promised, float)) ** 2))


def coordinator_loss(x_path, x_star, du_path, pi_path, pi_hat_path, lam1=1.0, lam2=2.5, beta=0.99):
    """Discounted finite-horizon loss over per-step arrays (leading axis = time)."""
    T = len(x_path)
    total = 0.0
    for k in range(T):
        total += beta ** k * (congestion_gap(x_path[k], x_star)
                              + lam1 * trajectory_volatility(du_path[k])
                              + lam2 * commitment_penalty(pi_path[k], pi_hat_path[k]))
    return total


def liquidity_sensitivity(b, b_crit=0.20, phi_smooth=1.0):
    """phi(b): toll sensitivity. Returns (phi, hand_to_mouth_flag)."""
    h2m = np.asarray(b) <= b_crit
    return np.where(h2m, 0.0, phi_smooth), h2m


def collision_barrier(d, d_safe=12.0, strength=1.0):
    """Psi_col(d): zero beyond d_safe, grows as (1/d - 1/d_safe)^2 inside it (chat leaves the form open)."""
    d = np.maximum(np.asarray(d, float), 1e-6)
    return np.where(d < d_safe, strength * (1.0 / d - 1.0 / d_safe) ** 2, 0.0)


def drone_reward(v_task, accel, kappa, b, pi, nearest_dist, b_crit=0.20, phi_smooth=1.0, d_safe=12.0):
    """Per-drone reward and the deferred-debt increment (hand-to-mouth drones owe the toll they did not feel)."""
    phi, h2m = liquidity_sensitivity(b, b_crit, phi_smooth)
    thrust = kappa * np.sum(np.asarray(accel, float) ** 2, axis=-1)
    reward = v_task - thrust - phi * pi - collision_barrier(nearest_dist, d_safe)
    debt = np.where(h2m, pi, 0.0)
    return reward, debt
