from __future__ import annotations

import jax
import jax.numpy as jnp
from uwm.layers.kalman_observer import DifferentiableEKF
from uwm.layers.physics_ude import UDE


def test_ekf_assimilation_gain():
    """Acceptance Target #6: Assimilation:

    at least 50% lower position RMSE than uncalibrated physics in unmodeled-force scenario with
    noisy sensors.
    """
    key = jax.random.PRNGKey(42)
    k1, k2, k3 = jax.random.split(key, 3)

    ude = UDE(state_dim=6, pos_dim=3, vel_dim=3, key=k1)
    ekf = DifferentiableEKF(state_dim=6, obs_dim=3, key=k2)

    # True trajectory with unmodeled force (drag)
    T = 100
    dt = 0.1
    state0 = jnp.array([100.0, 0.0, 0.0, 0.0, 1.2, 0.0], dtype=jnp.float32)

    true_params = {"grav_mu": 4.9, "drag_coeff": 0.2}
    misspecified_params = {"grav_mu": 4.9, "drag_coeff": 0.0}  # unmodeled drag

    true_traj, _ = ude.integrate(state0, (0.0, T * dt), true_params, dt0=dt)
    raw_physics_traj, _ = ude.integrate(state0, (0.0, T * dt), misspecified_params, dt0=dt)

    # Noisy sensor readings: pos_true + N(0, sigma^2)
    sensor_noise_sigma = 0.05
    noise = jax.random.normal(k3, (T, 3)) * sensor_noise_sigma
    noisy_measurements = true_traj[:, :3] + noise

    # Assimilate with EKF
    ekf = DifferentiableEKF(state_dim=6, obs_dim=3, q_init=1e-2, r_init=float(sensor_noise_sigma**2), key=k2)
    H = jnp.zeros((3, 6)).at[:3, :3].set(jnp.eye(3))
    F_jac = jnp.eye(6)

    def filter_step(carry, obs):
        mean, cov = carry
        dx = ude.rhs(0.0, mean, misspecified_params)
        mean_pred = (mean + jnp.float32(dt) * dx).astype(jnp.float32)
        mean_pred, cov_pred = ekf.predict(mean_pred, cov, F_jac)
        mean_up, cov_up, _ = ekf.update(mean_pred, cov_pred, obs, H, obs_valid=True)
        return (mean_up.astype(jnp.float32), cov_up.astype(jnp.float32)), mean_up[:3].astype(jnp.float32)

    _, ekf_positions = jax.lax.scan(
        filter_step,
        (state0, (jnp.eye(6, dtype=jnp.float32) * jnp.float32(0.1))),
        noisy_measurements.astype(jnp.float32)
    )

    rmse_physics = float(jnp.sqrt(jnp.mean((raw_physics_traj[:, :3] - true_traj[:, :3]) ** 2)))
    rmse_ekf = float(jnp.sqrt(jnp.mean((ekf_positions - true_traj[:, :3]) ** 2)))

    improvement_ratio = rmse_ekf / rmse_physics
    print(f"Physics RMSE: {rmse_physics:.4f}, EKF RMSE: {rmse_ekf:.4f}, Ratio: {improvement_ratio:.2%}")
    assert improvement_ratio <= 0.50, f"EKF failed to achieve 50% RMSE reduction: {improvement_ratio:.2%}"
