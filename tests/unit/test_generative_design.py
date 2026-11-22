"""Unit tests for Layer 9: Generative Design."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from uwm.core.domain import DesignSpaceSpec
from uwm.layers.generative_design import DesignDiffusion, guided_sample


@pytest.fixture
def dummy_design_space() -> DesignSpaceSpec:
    dim = 8
    lower = jnp.full((dim,), -2.0, dtype=jnp.float32)
    upper = jnp.full((dim,), 2.0, dtype=jnp.float32)
    return DesignSpaceSpec(
        dim=dim,
        lower=lower,
        upper=upper,
        geom_latent_slice=slice(0, 4),
        mass_budget=5.0,
        min_wall_thickness=0.05,
        description=[f"feat_{i}" for i in range(dim)],
    )


def test_diffusion_loss_non_negative(prng_key, dummy_design_space):
    k1, k2, k3 = jax.random.split(prng_key, 3)
    model = DesignDiffusion(
        design_dim=dummy_design_space.dim,
        cond_dim=4,
        hidden_dim=32,
        n_res_blocks=2,
        key=k1,
    )

    B = 16
    x0 = jax.random.uniform(k2, (B, dummy_design_space.dim), minval=-1.0, maxval=1.0)
    c = jax.random.normal(k3, (B, 4))

    loss_val = model.loss(x0, c, key=prng_key)
    assert float(loss_val) >= 0.0, f"Loss must be non-negative, got {loss_val}"


def test_guided_sample_shape_and_bounds(prng_key, dummy_design_space):
    k1, k2 = jax.random.split(prng_key)
    model = DesignDiffusion(
        design_dim=dummy_design_space.dim,
        cond_dim=4,
        hidden_dim=32,
        n_res_blocks=2,
        key=k1,
    )

    n_samples = 5
    c = jnp.ones(4, dtype=jnp.float32)

    def dummy_twin_obj(x):
        # Quadratic objective favoring values near 0.5
        return jnp.sum((x - 0.5) ** 2)

    samples, diag = guided_sample(
        model,
        twin_obj_fn=dummy_twin_obj,
        constraints_fn=None,
        design_space=dummy_design_space,
        c=c,
        n_samples=n_samples,
        cfg_scale=1.5,
        guidance_scale=0.5,
        key=k2,
        n_steps=10,
    )

    # Check sample shape
    assert samples.shape == (n_samples, dummy_design_space.dim)

    # Constraint projection clips to bounds
    assert jnp.all(samples >= dummy_design_space.lower - 1e-5)
    assert jnp.all(samples <= dummy_design_space.upper + 1e-5)
    assert "n_steps" in diag


def test_archive_update_changes_archive(prng_key, dummy_design_space):
    k1, k2, k3 = jax.random.split(prng_key, 3)
    model = DesignDiffusion(
        design_dim=dummy_design_space.dim,
        cond_dim=4,
        hidden_dim=32,
        n_res_blocks=2,
        archive_grid_size=5,
        key=k1,
    )

    assert jnp.sum(model.archive_occupied) == 0

    N = 8
    designs = jax.random.normal(k2, (N, dummy_design_space.dim))
    metrics = jnp.array([[float(i) * 0.1] for i in range(N)])  # lower metric = higher reward
    features = jax.random.uniform(k3, (N, 2), minval=-1.0, maxval=1.0)

    updated_model = model.archive_update(designs, metrics, features)
    occupied_count = int(jnp.sum(updated_model.archive_occupied))
    assert occupied_count > 0, "Archive should contain occupied cells after update"
    assert updated_model.archive_rewards.max() > -1e8
