from __future__ import annotations

import jax
import jax.numpy as jnp
from uwm.layers.materials_chem import KineticsODE


def test_kinetics_mass_conservation():
    key = jax.random.PRNGKey(0)
    ode = KineticsODE(n_species=4, n_reactions=2, hidden_dim=24, key=key)

    y0 = jnp.array([1.0, 1.0, 0.0, 0.0])  # sum = 2.0
    traj, stats = ode.integrate(y0, t0=0.0, t1=1.0, dt0=0.01)

    assert stats["mass_conserved"]
    assert stats["mass_conservation_error"] < 1e-6
    # Final state conserved
    y_final = traj[-1]
    assert abs(float(jnp.sum(y_final)) - 2.0) < 1e-6
