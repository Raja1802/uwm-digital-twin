from __future__ import annotations

import jax
import jax.numpy as jnp
from uwm.layers.geometry_spatial import DeepSDF, inverse_design_sdf


def test_inverse_design_convergence():
    key = jax.random.PRNGKey(0)
    k1, k2 = jax.random.split(key)
    sdf = DeepSDF(geom_dim=8, hidden_dim=32, n_layers=2, key=k1)

    # Target: minimize distance to target vector
    target_z = jnp.ones(8) * 0.5

    def obj_fn(z):
        return jnp.sum((z - target_z) ** 2)

    def cons_fn(z):
        return {"bound": jnp.max(jnp.abs(z)) - 2.0}

    z_init = jnp.zeros(8)
    z_opt, log = inverse_design_sdf(sdf, obj_fn, cons_fn, z_init, n_steps=30, key=k2)

    assert log["final_loss"] < log["loss_history"][0]
    assert jnp.allclose(z_opt, target_z, atol=0.2)
