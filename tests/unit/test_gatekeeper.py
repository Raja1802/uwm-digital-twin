from __future__ import annotations

import jax
import jax.numpy as jnp
from uwm.layers.math_invariants import RuntimeGatekeeper


def test_gatekeeper_safe_action():
    key = jax.random.PRNGKey(0)
    gatekeeper = RuntimeGatekeeper(state_dim=6, act_dim=3, key=key)

    state = jnp.zeros(6)
    safe_action = jnp.array([0.2, -0.1, 0.0])

    def constraints_fn(s, a):
        return {"bound": jnp.max(jnp.abs(a)) - 1.0}

    action_out, modified, c_vals = gatekeeper(state, safe_action, constraints_fn)
    assert not modified
    assert jnp.allclose(action_out, safe_action)
    assert c_vals["bound"] <= 0.0


def test_gatekeeper_projects_unsafe_action():
    key = jax.random.PRNGKey(1)
    gatekeeper = RuntimeGatekeeper(state_dim=6, act_dim=3, key=key)

    state = jnp.zeros(6)
    unsafe_action = jnp.array([5.0, -10.0, 20.0])  # exceeds [-1, 1]

    def constraints_fn(s, a):
        return {"bound": jnp.max(jnp.abs(a)) - 1.0}

    action_out, modified, c_vals = gatekeeper(state, unsafe_action, constraints_fn)
    assert modified
    # Output must be safe!
    assert c_vals["bound"] <= 0.0
    assert jnp.max(jnp.abs(action_out)) <= 1.0
