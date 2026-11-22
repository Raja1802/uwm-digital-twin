"""Unit tests for KoopmanLQR (Layer 6)."""

import jax
import jax.numpy as jnp
import pytest
from uwm.layers.koopman_control import DeepKoopman, KoopmanLQR


def test_lqr_gain_shape(prng_key):
    k1 = prng_key
    state_dim = 6
    koopman_dim = 16
    act_dim = 3
    koop = DeepKoopman(
        state_dim=state_dim, koopman_dim=koopman_dim, act_dim=act_dim, hidden_dim=32, key=k1
    )
    lqr = KoopmanLQR(koop, q_weight=1.0, r_weight=0.1)

    gain = lqr.gain()
    assert gain.shape == (act_dim, koopman_dim)
    assert jnp.all(jnp.isfinite(gain))


def test_lqr_action_bounds(prng_key):
    k1, k2, k3 = jax.random.split(prng_key, 3)
    state_dim = 6
    koopman_dim = 16
    act_dim = 3
    koop = DeepKoopman(
        state_dim=state_dim, koopman_dim=koopman_dim, act_dim=act_dim, hidden_dim=32, key=k1
    )
    lqr = KoopmanLQR(koop, q_weight=1.0, r_weight=0.1)

    state = jax.random.normal(k2, (state_dim,)) * 100.0
    z_ref = jax.random.normal(k3, (koopman_dim,))

    action = lqr(state, z_ref)
    assert action.shape == (act_dim,)
    assert jnp.all(action >= -10.0)
    assert jnp.all(action <= 10.0)
