from __future__ import annotations

import jax
import jax.numpy as jnp
from uwm.core.state import WorldState


def test_world_state_creation():
    state = WorldState(
        position=jnp.array([1.0, 2.0, 3.0]),
        velocity=jnp.array([0.1, 0.2, 0.3]),
        energy_temp=jnp.array([10.0, 300.0]),
        geometry_latent=jnp.zeros(16),
        material_props=jnp.array([1e9, 20.0, 0.0]),
        boundary_params=jnp.array([9.81, 0.05, 1e7, 400.0]),
        control_action=jnp.array([0.0, 0.0, 0.0]),
        surprise_metric=jnp.array([0.0]),
        aux=None,
        time=jnp.array([0.0]),
        mode=1,
    )

    assert state.position.shape == (3,)
    assert state.velocity.shape == (3,)
    assert state.geometry_latent.shape == (16,)
    assert state.mode == 1

    # Check JAX PyTree flattening and unflattening
    leaves, treedef = jax.tree_util.tree_flatten(state)
    reconstructed = jax.tree_util.tree_unflatten(treedef, leaves)
    assert jnp.allclose(state.position, reconstructed.position)
