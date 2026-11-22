"""Unit tests for DifferentiableEKF and EnsembleEKF (Layer 5)."""

import jax
import jax.numpy as jnp
import pytest
from uwm.layers.kalman_observer import DifferentiableEKF, EnsembleEKF


def test_ekf_predict_update_shapes(prng_key):
    k1, k2, k3 = jax.random.split(prng_key, 3)
    state_dim = 6
    obs_dim = 3
    ekf = DifferentiableEKF(state_dim=state_dim, obs_dim=obs_dim, key=k1)

    mean = jax.random.normal(k2, (state_dim,))
    cov = jnp.eye(state_dim) * 0.1
    F_jac = jnp.eye(state_dim)

    # Predict
    pred_mean, pred_cov = ekf.predict(mean, cov, F_jac)
    assert pred_mean.shape == (state_dim,)
    assert pred_cov.shape == (state_dim, state_dim)

    # Update
    obs = jax.random.normal(k3, (obs_dim,))
    H = jnp.zeros((obs_dim, state_dim)).at[:obs_dim, :obs_dim].set(jnp.eye(obs_dim))

    upd_mean, upd_cov, surprise = ekf.update(pred_mean, pred_cov, obs, H, obs_valid=True)
    assert upd_mean.shape == (state_dim,)
    assert upd_cov.shape == (state_dim, state_dim)
    assert surprise.shape == (1,)


def test_ekf_nis_nonnegative(prng_key):
    k1, k2, k3 = jax.random.split(prng_key, 3)
    state_dim = 4
    obs_dim = 2
    ekf = DifferentiableEKF(state_dim=state_dim, obs_dim=obs_dim, key=k1)

    mean = jax.random.normal(k2, (state_dim,))
    cov = jnp.eye(state_dim) * 0.05
    obs = jax.random.normal(k3, (obs_dim,))
    H = jnp.zeros((obs_dim, state_dim)).at[:obs_dim, :obs_dim].set(jnp.eye(obs_dim))

    _, _, surprise = ekf.update(mean, cov, obs, H, obs_valid=True)
    assert surprise[0] >= 0.0
    assert jnp.isfinite(surprise[0])


def test_ekf_dropout_skips_update(prng_key):
    k1, k2, k3 = jax.random.split(prng_key, 3)
    state_dim = 4
    obs_dim = 2
    ekf = DifferentiableEKF(state_dim=state_dim, obs_dim=obs_dim, key=k1)

    mean = jax.random.normal(k2, (state_dim,))
    cov = jnp.eye(state_dim) * 0.05
    obs = jax.random.normal(k3, (obs_dim,))
    H = jnp.zeros((obs_dim, state_dim)).at[:obs_dim, :obs_dim].set(jnp.eye(obs_dim))

    upd_mean, upd_cov, surprise = ekf.update(mean, cov, obs, H, obs_valid=False)

    assert jnp.allclose(upd_mean, mean)
    assert jnp.allclose(upd_cov, cov)
    assert float(surprise[0]) == 0.0


def test_ensemble_ekf(prng_key):
    k1, k2, k3 = jax.random.split(prng_key, 3)
    state_dim = 4
    obs_dim = 2
    n_members = 5
    ens_ekf = EnsembleEKF(state_dim=state_dim, obs_dim=obs_dim, n_members=n_members, key=k1)

    means = jax.random.normal(k2, (n_members, state_dim))
    covs = jnp.stack([jnp.eye(state_dim) * 0.05 for _ in range(n_members)])
    obs = jax.random.normal(k3, (obs_dim,))
    H = jnp.zeros((obs_dim, state_dim)).at[:obs_dim, :obs_dim].set(jnp.eye(obs_dim))
    F_jac = jnp.eye(state_dim)

    ens_mean, ens_cov, surprise = ens_ekf(means, covs, obs, H, F_jac, obs_valid=True)
    assert ens_mean.shape == (state_dim,)
    assert ens_cov.shape == (state_dim, state_dim)
    assert surprise.shape == (1,)
    assert surprise[0] >= 0.0
