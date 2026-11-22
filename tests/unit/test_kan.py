from __future__ import annotations

import jax
import jax.numpy as jnp
from uwm.layers.math_invariants import KANLayer


def test_kan_layer_forward():
    key = jax.random.PRNGKey(0)
    layer = KANLayer(in_dim=3, out_dim=2, grid_pts=5, order=3, key=key)

    x = jnp.array([0.5, -0.2, 1.0])
    out = layer(x)

    assert out.shape == (2,)
    assert not jnp.any(jnp.isnan(out))

    # Test parameter budget (<= 5000)
    leaves = jax.tree_util.tree_leaves(layer)
    param_count = sum(l.size for l in leaves if hasattr(l, "size"))
    assert param_count <= 5000, f"KAN params {param_count} exceeds 5000 budget!"


def test_kan_symbolic_extraction():
    key = jax.random.PRNGKey(1)
    layer = KANLayer(in_dim=2, out_dim=2, key=key)
    formulas = layer.symbolic_extract()

    assert len(formulas) == 2
    for f in formulas:
        assert isinstance(f, str)
