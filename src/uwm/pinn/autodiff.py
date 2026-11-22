"""UWM v3 Autodiff Helpers for Physics-Informed Neural Networks.

Exact first and second order differential operators computed via JAX forward-over-reverse
mode automatic differentiation. Verified against finite differences in float64.
"""

from __future__ import annotations

from typing import Callable
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float


def spatial_gradient_scalar(
    fn: Callable[[Float[Array, "D"]], Float[Array, ""]],
    x: Float[Array, "D"],
) -> Float[Array, "D"]:
    """Compute exact gradient vector grad(fn)(x) using forward-mode or reverse-mode autodiff."""
    return jax.grad(fn)(x)


def laplacian_scalar(
    fn: Callable[[Float[Array, "D"]], Float[Array, ""]],
    x: Float[Array, "D"],
) -> Float[Array, ""]:
    """Compute trace of Hessian (Laplacian: sum_i d2(fn)/dx_i^2) using forward-over-reverse JVP."""
    dim = x.shape[0]

    def _grad_comp(coords):
        return jax.grad(fn)(coords)

    def _body_fun(i, acc):
        e_i = jnp.zeros(dim, dtype=x.dtype).at[i].set(1.0)
        _, d2_i = jax.jvp(_grad_comp, (x,), (e_i,))
        return acc + d2_i[i]

    return jax.lax.fori_loop(0, dim, _body_fun, jnp.asarray(0.0, dtype=x.dtype))


def time_derivative(
    fn: Callable[[Float[Array, "D_spatial"], Float[Array, ""]], Float[Array, ""]],
    x: Float[Array, "D_spatial"],
    t: Float[Array, ""],
) -> Float[Array, ""]:
    """Compute temporal derivative dT/dt."""
    return jax.grad(lambda tau: fn(x, tau))(t)


def advection_term(
    T_fn: Callable[[Float[Array, "3"]], Float[Array, ""]],
    x: Float[Array, "3"],
    u: Float[Array, "3"],
) -> Float[Array, ""]:
    """Compute advective rate u . grad(T)."""
    grad_T = jax.grad(T_fn)(x)
    return jnp.dot(u, grad_T)


def finite_difference_gradient(
    fn: Callable[[Float[Array, "D"]], Float[Array, ""]],
    x: Float[Array, "D"],
    eps: float = 1e-5,
) -> Float[Array, "D"]:
    """Central finite difference approximation for numerical verification."""
    dim = x.shape[0]
    grads = []
    for i in range(dim):
        dx = jnp.zeros(dim, dtype=x.dtype).at[i].set(eps)
        f_plus = fn(x + dx)
        f_minus = fn(x - dx)
        grads.append((f_plus - f_minus) / (2.0 * eps))
    return jnp.stack(grads, axis=0)


def finite_difference_laplacian(
    fn: Callable[[Float[Array, "D"]], Float[Array, ""]],
    x: Float[Array, "D"],
    eps: float = 1e-4,
) -> Float[Array, ""]:
    """Central finite difference Laplacian for numerical verification."""
    dim = x.shape[0]
    f_center = fn(x)
    lap = jnp.asarray(0.0, dtype=x.dtype)
    for i in range(dim):
        dx = jnp.zeros(dim, dtype=x.dtype).at[i].set(eps)
        f_plus = fn(x + dx)
        f_minus = fn(x - dx)
        d2 = (f_plus - 2.0 * f_center + f_minus) / (eps**2)
        lap = lap + d2
    return lap
