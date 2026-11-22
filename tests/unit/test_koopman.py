"""Unit tests for DeepKoopman (Layer 6)."""

import jax
import jax.numpy as jnp
import pytest
from uwm.layers.koopman_control import DeepKoopman


def test_koopman_encode_decode_shapes(prng_key):
    k1, k2 = jax.random.split(prng_key)
    state_dim = 6
    koopman_dim = 16
    act_dim = 3
    koop = DeepKoopman(
        state_dim=state_dim, koopman_dim=koopman_dim, act_dim=act_dim, hidden_dim=32, key=k1
    )

    state = jax.random.normal(k2, (state_dim,))
    z = koop.encode(state)
    assert z.shape == (koopman_dim,)

    state_rec = koop.decode(z)
    assert state_rec.shape == (state_dim,)
    assert jnp.all(jnp.isfinite(state_rec))


def test_koopman_rollout_shape(prng_key):
    k1, k2, k3 = jax.random.split(prng_key, 3)
    state_dim = 6
    koopman_dim = 16
    act_dim = 3
    T = 20
    koop = DeepKoopman(
        state_dim=state_dim, koopman_dim=koopman_dim, act_dim=act_dim, hidden_dim=32, key=k1
    )

    z0 = jax.random.normal(k2, (koopman_dim,))
    actions = jax.random.normal(k3, (T, act_dim)) * 0.1

    z_traj = koop.rollout(z0, actions)
    assert z_traj.shape == (T, koopman_dim)
    assert jnp.all(jnp.isfinite(z_traj))


def test_koopman_losses_keys(prng_key):
    k1, k2, k3 = jax.random.split(prng_key, 3)
    state_dim = 6
    koopman_dim = 16
    act_dim = 3
    T = 15
    koop = DeepKoopman(
        state_dim=state_dim, koopman_dim=koopman_dim, act_dim=act_dim, hidden_dim=32, key=k1
    )

    states = jax.random.normal(k2, (T, state_dim))
    actions = jax.random.normal(k3, (T, act_dim))

    losses = koop.losses(states, actions, n_step=5)
    assert isinstance(losses, dict)
    assert len(losses) == 3
    for k, val in losses.items():
        assert val >= 0.0
        assert jnp.isfinite(val)
