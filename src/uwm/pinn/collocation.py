"""UWM v3 Collocation Sampling & Residual-Adaptive Refinement.

Sobol sequence and Latin Hypercube sampling with residual-driven spatial-temporal refinement.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray


def sample_latin_hypercube(
    n_samples: int,
    dim: int,
    low: Float[Array, "dim"],
    high: Float[Array, "dim"],
    *,
    key: PRNGKeyArray,
) -> Float[Array, "n_samples dim"]:
    """Generate space-filling Latin Hypercube samples within coordinate bounding box."""
    keys = jax.random.split(key, dim + 1)
    samples = []

    for d in range(dim):
        intervals = jnp.linspace(0.0, 1.0, n_samples + 1)
        sub_intervals = intervals[:-1]
        u = jax.random.uniform(keys[d], (n_samples,))
        grid_pts = sub_intervals + u / float(n_samples)
        # Permute coordinates along dimension d
        perm = jax.random.permutation(keys[-1], n_samples)
        samples.append(grid_pts[perm])

    norm_pts = jnp.stack(samples, axis=-1)  # in [0, 1]
    return low + norm_pts * (high - low)


def adaptive_refinement(
    current_pts: Float[Array, "N dim"],
    residuals: Float[Array, "N"],
    n_new_pts: int,
    low: Float[Array, "dim"],
    high: Float[Array, "dim"],
    jitter_scale: float = 0.05,
    *,
    key: PRNGKeyArray,
) -> Float[Array, "n_new_pts dim"]:
    """Sample new collocation points concentrated in regions of maximum physics residual."""
    k1, k2 = jax.random.split(key)
    # Probability distribution proportional to absolute residual
    probs = jnp.abs(residuals) + 1e-6
    probs = probs / jnp.sum(probs)

    selected_indices = jax.random.choice(k1, current_pts.shape[0], shape=(n_new_pts,), p=probs)
    selected_centers = current_pts[selected_indices]

    # Add localized Gaussian perturbation
    box_size = high - low
    jitter = jax.random.normal(k2, shape=selected_centers.shape) * box_size * jitter_scale

    new_pts = jnp.clip(selected_centers + jitter, low, high)
    return new_pts
