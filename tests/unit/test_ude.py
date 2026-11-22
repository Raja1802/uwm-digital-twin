from __future__ import annotations

import jax
import jax.numpy as jnp
from uwm.layers.physics_ude import UDE


def test_ude_forward_and_integrate():
    key = jax.random.PRNGKey(0)
    ude = UDE(state_dim=6, pos_dim=3, vel_dim=3, hidden_dim=24, key=key)

    state0 = jnp.array([10.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    params = {"grav_mu": 4.9, "drag_coeff": 0.01}

    dx = ude.rhs(0.0, state0, params)
    assert dx.shape == (6,)
    assert not jnp.any(jnp.isnan(dx))

    traj, stats = ude.integrate(state0, (0.0, 1.0), params, dt0=0.1)
    assert traj.shape == (10, 6)
    assert not jnp.any(jnp.isnan(traj))
