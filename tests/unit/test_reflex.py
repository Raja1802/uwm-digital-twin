"""Unit tests for ReflexLoop (Layer 7)."""

import jax
import jax.numpy as jnp
import pytest
from uwm.layers.hierarchical_memory import ReflexLoop
from uwm.layers.koopman_control import DeepKoopman, KoopmanLQR
from uwm.layers.math_invariants import RuntimeGatekeeper


def test_reflex_action_shape(prng_key):
    k1, k2, k3, k4 = jax.random.split(prng_key, 4)
    state_dim = 6
    koopman_dim = 16
    act_dim = 3

    koop = DeepKoopman(
        state_dim=state_dim, koopman_dim=koopman_dim, act_dim=act_dim, hidden_dim=32, key=k1
    )
    lqr = KoopmanLQR(koop)
    gatekeeper = RuntimeGatekeeper(state_dim=state_dim, act_dim=act_dim, key=k2)
    reflex = ReflexLoop(gatekeeper, lqr, dt_reflex=0.01)

    state = jax.random.normal(k3, (state_dim,))
    z_ref = jax.random.normal(k4, (koopman_dim,))

    def constraints_fn(x, u):
        return {"actuator_limit": jnp.max(jnp.abs(u)) - 1.0}

    action, anomaly_flag = reflex(state, z_ref, constraints_fn)
    assert action.shape == (act_dim,)
    assert isinstance(bool(anomaly_flag), bool)


def test_reflex_anomaly_flag_bool(prng_key):
    k1, k2, k3, k4 = jax.random.split(prng_key, 4)
    state_dim = 6
    koopman_dim = 16
    act_dim = 3

    koop = DeepKoopman(
        state_dim=state_dim, koopman_dim=koopman_dim, act_dim=act_dim, hidden_dim=32, key=k1
    )
    lqr = KoopmanLQR(koop)
    gatekeeper = RuntimeGatekeeper(state_dim=state_dim, act_dim=act_dim, key=k2)
    reflex = ReflexLoop(gatekeeper, lqr, dt_reflex=0.01)

    state = jax.random.normal(k3, (state_dim,))
    z_ref = jnp.zeros(koopman_dim)

    def constraints_fn(x, u):
        return {"bound": jnp.max(jnp.abs(u)) - 5.0}

    surprise_high = jnp.array([10.0], dtype=jnp.float32)
    _, anomaly_high = reflex(state, z_ref, constraints_fn, surprise=surprise_high)
    assert isinstance(bool(anomaly_high), bool)
    assert bool(anomaly_high) is True

    surprise_low = jnp.array([0.1], dtype=jnp.float32)
    _, anomaly_low = reflex(state, z_ref, constraints_fn, surprise=surprise_low)
    assert isinstance(bool(anomaly_low), bool)
