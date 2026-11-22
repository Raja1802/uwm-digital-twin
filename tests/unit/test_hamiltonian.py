from __future__ import annotations

import jax
import jax.numpy as jnp
from uwm.layers.physics_ude import HamiltonianUDE


def test_hamiltonian_leapfrog_step():
    key = jax.random.PRNGKey(0)
    h_ude = HamiltonianUDE(state_dim=6, pos_dim=3, vel_dim=3, key=key)

    q0 = jnp.array([10.0, 0.0, 0.0])
    p0 = jnp.array([0.0, 0.5, 0.0])
    params = {"grav_mu": 4.9}

    H0 = float(h_ude.hamiltonian(q0, p0, params))
    q1, p1 = h_ude.leapfrog_step(q0, p0, dt=0.01, params=params)
    H1 = float(h_ude.hamiltonian(q1, p1, params))

    # Single symplectic step energy error must be tiny
    assert abs(H1 - H0) < 1e-4
