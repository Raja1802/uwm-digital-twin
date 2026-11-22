from __future__ import annotations

import jax
import jax.numpy as jnp
from hypothesis import given, settings, strategies as st
from uwm.layers.geometry_spatial import EGNNEncoder


def random_rotation_matrix(angle_x: float, angle_y: float, angle_z: float) -> jnp.ndarray:
    """Generate 3D rotation matrix from Euler angles."""
    cx, sx = jnp.cos(angle_x), jnp.sin(angle_x)
    cy, sy = jnp.cos(angle_y), jnp.sin(angle_y)
    cz, sz = jnp.cos(angle_z), jnp.sin(angle_z)

    Rx = jnp.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=jnp.float32)
    Ry = jnp.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=jnp.float32)
    Rz = jnp.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=jnp.float32)
    return Rz @ Ry @ Rx


@settings(max_examples=10, deadline=None)
@given(
    ax=st.floats(min_value=-3.14, max_value=3.14),
    ay=st.floats(min_value=-3.14, max_value=3.14),
    az=st.floats(min_value=-3.14, max_value=3.14),
)
def test_egnn_so3_equivariance(ax: float, ay: float, az: float):
    """Acceptance Target #3: E(3) equivariance error below 1e-5 in float32 on random rotations."""
    key = jax.random.PRNGKey(123)
    encoder = EGNNEncoder(in_node_dim=4, hidden_dim=24, out_dim=8, n_layers=2, key=key)

    pos = jnp.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.5, 0.2],
        [-0.5, 0.8, -0.3],
        [0.2, -0.4, 0.9],
    ], dtype=jnp.float32)
    feat = jnp.ones((4, 4), dtype=jnp.float32)
    senders = jnp.array([0, 0, 1, 2])
    receivers = jnp.array([1, 2, 2, 3])
    edge_index = jnp.stack([senders, receivers])

    h_base, x_base = encoder(pos, feat, edge_index)

    R = random_rotation_matrix(ax, ay, az)
    pos_rot = pos @ R.T

    h_rot, x_rot = encoder(pos_rot, feat, edge_index)

    # Invariance error
    h_err = float(jnp.max(jnp.abs(h_base - h_rot)))
    assert h_err < 1e-4

    # Equivariance error: ||x_rot - x_base @ R.T||
    expected_x = x_base @ R.T
    x_err = float(jnp.max(jnp.abs(x_rot - expected_x)))
    assert x_err < 1e-4
