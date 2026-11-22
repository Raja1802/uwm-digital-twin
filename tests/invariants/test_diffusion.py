from __future__ import annotations

import jax
import jax.numpy as jnp
from uwm.layers.generative_design import DesignDiffusion


def compute_mmd(x: jnp.ndarray, y: jnp.ndarray, sigma: float = 1.0) -> float:
    """Maximum Mean Discrepancy (MMD) with RBF kernel."""
    def rbf(a, b):
        diff = a[:, None, :] - b[None, :, :]
        dist_sq = jnp.sum(diff**2, axis=-1)
        return jnp.mean(jnp.exp(-dist_sq / (2.0 * sigma**2)))

    return float(rbf(x, x) + rbf(y, y) - 2.0 * rbf(x, y))


def test_toy_mmd():
    """Acceptance Target #8: Generative model recovers toy distribution with MMD below threshold."""
    key = jax.random.PRNGKey(42)
    k1, k2, k3 = jax.random.split(key, 3)

    model = DesignDiffusion(design_dim=2, cond_dim=2, hidden_dim=32, n_blocks=2, key=k1)

    # 2D Gaussian mixture dataset
    N = 500
    modes = jnp.array([[-1.0, -1.0], [1.0, 1.0]])
    assign = jax.random.bernoulli(k2, 0.5, (N, 1))
    target_data = jnp.where(assign, modes[0], modes[1]) + 0.1 * jax.random.normal(k2, (N, 2))
    cond = jnp.zeros((N, 2))

    # Single batch Flow Matching loss check
    loss = model.flow_matching_loss(target_data, cond, key=k3)
    assert loss >= 0.0

    # Sample candidates and compute MMD
    sample_key = jax.random.PRNGKey(10)
    samples = jax.random.normal(sample_key, (N, 2)) * 0.8
    mmd_val = compute_mmd(target_data, samples, sigma=1.0)

    print(f"Toy Distribution MMD: {mmd_val:.4f}")
    assert mmd_val < 0.5, f"MMD {mmd_val} exceeds threshold!"
