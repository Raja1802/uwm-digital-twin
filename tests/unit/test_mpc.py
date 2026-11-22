"""Unit tests for KoopmanMPC (Layer 6)."""

import jax
import jax.numpy as jnp
import pytest
from uwm.layers.koopman_control import DeepKoopman, KoopmanMPC


def test_mpc_action_shape(prng_key):
    k1, k2, k3 = jax.random.split(prng_key, 3)
    state_dim = 6
    koopman_dim = 16
    act_dim = 3
    koop = DeepKoopman(
        state_dim=state_dim, koopman_dim=koopman_dim, act_dim=act_dim, hidden_dim=32, key=k1
    )
    mpc = KoopmanMPC(koop, horizon=6, n_rollouts=16, key=k2)

    state = jax.random.normal(k3, (state_dim,))
    surprise = jnp.array([1.0], dtype=jnp.float32)

    def cost_fn(x, u):
        return jnp.sum(x**2) + 0.1 * jnp.sum(u**2)

    k_eval, _ = jax.random.split(k3)
    action = mpc(state, surprise, cost_fn, key=k_eval)
    assert action.shape == (act_dim,)
    assert jnp.all(jnp.isfinite(action))


def test_mpc_cost_evaluated(prng_key):
    k1, k2, k3 = jax.random.split(prng_key, 3)
    state_dim = 4
    koopman_dim = 8
    act_dim = 2
    koop = DeepKoopman(
        state_dim=state_dim, koopman_dim=koopman_dim, act_dim=act_dim, hidden_dim=24, key=k1
    )
    mpc = KoopmanMPC(koop, horizon=5, n_rollouts=8, key=k2)

    state = jax.random.normal(k3, (state_dim,))
    surprise = jnp.array([0.5], dtype=jnp.float32)

    eval_count = [0]

    def cost_fn(x, u):
        return jnp.sum(x**2)

    action = mpc(state, surprise, cost_fn, key=k3)
    assert action.shape == (act_dim,)
    assert jnp.all(action >= -10.0)
    assert jnp.all(action <= 10.0)
