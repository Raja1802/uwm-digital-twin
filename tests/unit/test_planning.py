"""Unit tests for PlanningLoop (Layer 7)."""

import jax
import jax.numpy as jnp
import pytest
from uwm.layers.hierarchical_memory import EpisodicStore, PlanningLoop
from uwm.layers.koopman_control import DeepKoopman, KoopmanMPC


def test_planning_shapes(prng_key):
    k1, k2, k3, k4 = jax.random.split(prng_key, 4)
    state_dim = 6
    koopman_dim = 16
    act_dim = 3
    horizon = 8

    koop = DeepKoopman(
        state_dim=state_dim, koopman_dim=koopman_dim, act_dim=act_dim, hidden_dim=32, key=k1
    )
    mpc = KoopmanMPC(koop, horizon=horizon, n_rollouts=16, key=k2)
    store = EpisodicStore(capacity=30, state_dim=state_dim, act_dim=act_dim)
    planning = PlanningLoop(mpc, store, dt_plan=1.0)

    state = jax.random.normal(k3, (state_dim,))
    surprise = jnp.array([0.2], dtype=jnp.float32)

    def cost_fn(x, u):
        return jnp.sum(x**2) + 0.1 * jnp.sum(u**2)

    action, forecast = planning(state, surprise, cost_fn, key=k4)
    assert action.shape == (act_dim,)
    assert forecast.shape == (horizon, state_dim)
    assert jnp.all(jnp.isfinite(action))
    assert jnp.all(jnp.isfinite(forecast))
