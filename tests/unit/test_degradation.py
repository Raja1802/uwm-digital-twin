from __future__ import annotations

import jax
import jax.numpy as jnp
from uwm.layers.materials_chem import DegradationSurrogate


def test_degradation_monotone():
    key = jax.random.PRNGKey(0)
    surrogate = DegradationSurrogate(env_dim=4, hidden_dim=24, key=key)

    props = jnp.array([2e9, 20.0, 0.0])  # [stiffness, cond, degradation]
    env_stress = jnp.array([0.8, 0.9, 0.5, 1.0])

    p1 = surrogate(props, env_stress, dt=1.0)
    p2 = surrogate(p1, env_stress, dt=1.0)

    # Monotone decrease in stiffness
    assert p1[0] <= props[0]
    assert p2[0] <= p1[0]

    # Monotone increase in degradation factor
    assert p1[2] >= props[2]
    assert p2[2] >= p1[2]
