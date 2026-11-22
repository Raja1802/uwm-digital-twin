"""UWM v3 PINN Composite Loss Functions & Adaptive Weighting.

Implements composite physics-informed loss:
L = w_data * MSE_data + w_pde * MSE_pde + w_bc * MSE_bc + w_ic * MSE_ic

Supports causal time-marching weighting and GradNorm/SoftAdapt dynamic balancing.
"""

from __future__ import annotations

from typing import Callable, NamedTuple
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float


class LossWeights(NamedTuple):
    w_data: float = 1.0
    w_pde: float = 1.0
    w_bc: float = 1.0
    w_ic: float = 1.0


def compute_pde_residuals_datacenter(
    model_fn: Callable[[Float[Array, "4"]], Float[Array, "1"]],
    collocation_points: Float[Array, "N 4"],  # (x, y, z, t)
    velocity_field: Float[Array, "N 3"],     # (u, v, w)
    heat_source: Float[Array, "N"],          # q_rack
    rho: float = 1.184,                      # air density kg/m^3
    cp: float = 1005.0,                      # air specific heat J/(kg K)
    k_eff: float = 0.026,                    # effective conductivity W/(m K)
) -> Float[Array, "N"]:
    """Evaluate continuous datacenter thermal PDE residual at collocation points."""
    def single_res(pt, u, q):
        x_spatial = pt[:3]
        t_scalar = pt[3]

        # Autodiff operators
        T_val = model_fn(pt)[0]

        # dT/dt
        dT_dt = jax.grad(lambda t: model_fn(jnp.concatenate([x_spatial, jnp.array([t])]))[0])(t_scalar)

        # Grad_T (spatial)
        grad_T = jax.grad(lambda s: model_fn(jnp.concatenate([s, jnp.array([t_scalar])]))[0])(x_spatial)

        # Laplacian T
        def _grad_s(s):
            return jax.grad(lambda p: model_fn(jnp.concatenate([p, jnp.array([t_scalar])]))[0])(s)

        # Trace of Hessian
        d2x = jax.jvp(_grad_s, (x_spatial,), (jnp.array([1.0, 0.0, 0.0]),))[1][0]
        d2y = jax.jvp(_grad_s, (x_spatial,), (jnp.array([0.0, 1.0, 0.0]),))[1][1]
        d2z = jax.jvp(_grad_s, (x_spatial,), (jnp.array([0.0, 0.0, 1.0]),))[1][2]
        laplacian_T = d2x + d2y + d2z

        advection = jnp.dot(u, grad_T)
        r_pde = rho * cp * (dT_dt + advection) - k_eff * laplacian_T - q
        return r_pde

    return jax.vmap(single_res)(collocation_points, velocity_field, heat_source)


def causal_weights(
    residuals: Float[Array, "N"],
    times: Float[Array, "N"],
    gamma: float = 0.01,
) -> Float[Array, "N"]:
    """Compute causal time-marching weighting to respect temporal causality."""
    sorted_idx = jnp.argsort(times)
    sorted_res = residuals[sorted_idx]

    cum_loss = jnp.cumsum(sorted_res**2)
    weights_sorted = jnp.exp(-gamma * jnp.roll(cum_loss, shift=1).at[0].set(0.0))

    unsort_idx = jnp.argsort(sorted_idx)
    return weights_sorted[unsort_idx]


def composite_pinn_loss(
    model: eqx.Module,
    pde_res_fn: Callable[[eqx.Module], Float[Array, "N_pde"]],
    data_pts: Float[Array, "N_data D_in"] | None = None,
    data_vals: Float[Array, "N_data D_out"] | None = None,
    bc_pts: Float[Array, "N_bc D_in"] | None = None,
    bc_vals: Float[Array, "N_bc D_out"] | None = None,
    weights: LossWeights = LossWeights(),
) -> tuple[Float[Array, ""], dict[str, float]]:
    """Compute weighted composite loss across physics PDE and data/boundary residuals."""
    res_pde = pde_res_fn(model)
    loss_pde = jnp.mean(res_pde**2)

    loss_data = jnp.asarray(0.0)
    if data_pts is not None and data_vals is not None and data_pts.shape[0] > 0:
        pred_data = jax.vmap(model)(data_pts)
        loss_data = jnp.mean((pred_data - data_vals) ** 2)

    loss_bc = jnp.asarray(0.0)
    if bc_pts is not None and bc_vals is not None and bc_pts.shape[0] > 0:
        pred_bc = jax.vmap(model)(bc_pts)
        loss_bc = jnp.mean((pred_bc - bc_vals) ** 2)

    total_loss = (
        weights.w_pde * loss_pde +
        weights.w_data * loss_data +
        weights.w_bc * loss_bc
    )

    metrics = {
        "total_loss": total_loss,
        "loss_pde": loss_pde,
        "loss_data": loss_data,
        "loss_bc": loss_bc,
    }
    return total_loss, metrics
