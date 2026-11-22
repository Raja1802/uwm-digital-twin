from __future__ import annotations

import jax
import jax.numpy as jnp
from uwm.layers.geometry_spatial import DeepSDF


def test_deepsdf_sphere_properties():
    key = jax.random.PRNGKey(0)
    sdf = DeepSDF(geom_dim=16, hidden_dim=64, n_layers=2, key=key)
    z = jnp.zeros(16)

    # Point outside unit sphere (r = 2.0)
    pt_outside = jnp.array([2.0, 0.0, 0.0])
    val_out = float(sdf(pt_outside, z)[0])
    assert val_out > 0.0

    # Point inside unit sphere (r = 0.5)
    pt_inside = jnp.array([0.5, 0.0, 0.0])
    val_in = float(sdf(pt_inside, z)[0])
    assert val_in < 0.0

    # Point on surface (r = 1.0)
    pt_surface = jnp.array([1.0, 0.0, 0.0])
    val_surf = float(sdf(pt_surface, z)[0])
    assert abs(val_surf) < 0.2


def test_deepsdf_geometry_metrics():
    key = jax.random.PRNGKey(1)
    sdf = DeepSDF(geom_dim=16, hidden_dim=64, n_layers=2, key=key)
    z = jnp.zeros(16)

    metrics = sdf.geometry_metrics(z)
    assert metrics["volume"] > 0.0
    assert metrics["mass"] > 0.0
    assert metrics["min_wall_thickness"] > 0.0
    assert metrics["center_of_mass"].shape == (3,)
    assert metrics["inertia"].shape == (3, 3)
