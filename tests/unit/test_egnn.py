from __future__ import annotations

import jax
import jax.numpy as jnp
from uwm.layers.geometry_spatial import EGNNEncoder


def test_egnn_rotation_equivariance():
    key = jax.random.PRNGKey(42)
    encoder = EGNNEncoder(in_node_dim=4, hidden_dim=24, out_dim=8, n_layers=2, key=key)

    # 4 nodes in 3D
    N = 4
    pos = jnp.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    feat = jnp.ones((N, 4))
    # Fully connected edges
    senders = jnp.array([0, 0, 0, 1, 1, 2])
    receivers = jnp.array([1, 2, 3, 2, 3, 3])
    edge_index = jnp.stack([senders, receivers])

    h_orig, x_orig = encoder(pos, feat, edge_index)

    # Apply 3D rotation matrix (90 deg around Z axis)
    R = jnp.array([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    pos_rot = pos @ R.T

    h_rot, x_rot = encoder(pos_rot, feat, edge_index)

    # 1. Invariant features h must match identically: ||h_orig - h_rot|| < 1e-4
    h_err = jnp.max(jnp.abs(h_orig - h_rot))
    assert h_err < 1e-4, f"Node embeddings are not invariant: {h_err}"

    # 2. Equivariant positions: x_rot must equal x_orig @ R.T
    expected_x_rot = x_orig @ R.T
    x_err = jnp.max(jnp.abs(x_rot - expected_x_rot))
    assert x_err < 1e-4, f"Coordinates are not equivariant: {x_err}"
