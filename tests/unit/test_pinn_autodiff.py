import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import pytest

from uwm.pinn.autodiff import (
    finite_difference_gradient,
    finite_difference_laplacian,
    laplacian_scalar,
    spatial_gradient_scalar,
)
from uwm.pinn.nondim import (
    DEFAULT_DATACENTER_SCALES,
    denormalize_coords,
    denormalize_temperature,
    normalize_coords,
    normalize_temperature,
)


def test_autodiff_vs_finite_difference_float64():
    """Gate 1: Verify autodiff first and second derivatives on T(x,t) = sin(pi*x)*exp(-alpha*pi^2*t).

    Must match finite differences with relative error < 1e-5 in float64.
    """
    alpha = 0.05

    def exact_T(x_vec):
        x = x_vec[0]
        t = x_vec[1]
        return jnp.sin(jnp.pi * x) * jnp.exp(-alpha * (jnp.pi**2) * t)

    test_pt = jnp.array([0.35, 0.42], dtype=jnp.float64)

    # Gradient check
    ad_grad = spatial_gradient_scalar(exact_T, test_pt)
    fd_grad = finite_difference_gradient(exact_T, test_pt, eps=1e-5)
    rel_grad_err = jnp.linalg.norm(ad_grad - fd_grad) / jnp.linalg.norm(ad_grad)
    assert rel_grad_err < 1e-5, f"Relative gradient error too high: {rel_grad_err}"

    # Laplacian check
    ad_lap = laplacian_scalar(exact_T, test_pt)
    fd_lap = finite_difference_laplacian(exact_T, test_pt, eps=1e-4)
    rel_lap_err = jnp.abs(ad_lap - fd_lap) / jnp.abs(ad_lap)
    assert rel_lap_err < 1e-4, f"Relative laplacian error too high: {rel_lap_err}"


def test_nondim_roundtrip():
    """Gate 1: Verify dimensionless coordinate & temperature scaling round-trip precision."""
    scales = DEFAULT_DATACENTER_SCALES
    coords = jnp.array([[2.5, 3.2, 1.8, 1200.0], [8.0, 0.5, 2.7, 3000.0]], dtype=jnp.float32)

    norm_c = normalize_coords(coords, scales)
    assert jnp.all(norm_c >= -1.0) and jnp.all(norm_c <= 1.0)

    recon_c = denormalize_coords(norm_c, scales)
    max_err = jnp.max(jnp.abs(coords - recon_c))
    assert max_err < 1e-5, f"Coordinate round-trip reconstruction error: {max_err}"

    # Temperature
    T_orig = jnp.array([285.0, 310.0, 355.0], dtype=jnp.float32)
    norm_T = normalize_temperature(T_orig, scales)
    recon_T = denormalize_temperature(norm_T, scales)
    assert jnp.max(jnp.abs(T_orig - recon_T)) < 1e-5
