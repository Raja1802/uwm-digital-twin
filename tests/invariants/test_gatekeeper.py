from __future__ import annotations

import jax
import jax.numpy as jnp
from uwm.layers.math_invariants import RuntimeGatekeeper


def test_gatekeeper_zero_violations():
    """Acceptance Target #5: Gatekeeper fuzz:

    zero limit-violating actions emitted over 100,000 random actions.
    """
    key = jax.random.PRNGKey(42)
    k1, k2 = jax.random.split(key)
    gatekeeper = RuntimeGatekeeper(state_dim=6, act_dim=3, key=k1)

    state = jnp.zeros(6)

    def constraints_fn(s, a):
        # Strict hard limit: max absolute control thrust <= 1.0
        return {"actuator_limit": jnp.max(jnp.abs(a)) - 1.0}

    # Generate 100,000 random proposed actions in range [-10.0, 10.0]
    n_fuzz = 100000
    random_actions = jax.random.uniform(k2, (n_fuzz, 3), minval=-10.0, maxval=10.0)

    def check_action(action):
        safe_a, _, c_vals = gatekeeper(state, action, constraints_fn)
        # Any violation > 0.0?
        is_violation = (c_vals["actuator_limit"] > 1e-6) | jnp.any(jnp.abs(safe_a) > 1.0 + 1e-6)
        return is_violation

    # Vectorized execution
    violations = jax.vmap(check_action)(random_actions)
    total_violations = int(jnp.sum(violations))

    print(f"Gatekeeper Fuzz Violations over {n_fuzz} actions: {total_violations}")
    assert total_violations == 0, f"Found {total_violations} violations in gatekeeper fuzz!"
