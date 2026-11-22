import jax
import jax.numpy as jnp
import pytest

from uwm.pinn.losses import composite_pinn_loss
from uwm.pinn.networks import ThermalPINNNetwork
from uwm.pinn.trainer import train_pinn_adam


def test_pinn_1d_analytic_heat_conduction():
    """Gate 2: Physics test on 1D heat equation dT/dt = alpha * d2T/dx2.

    Analytic solution: T_exact(x, t) = sin(pi*x)*exp(-alpha*pi^2*t)
    PINN relative L2 error must be below 1.5% (< 0.015).
    """
    alpha = 0.1
    key = jax.random.PRNGKey(42)

    # Coordinates in [0, 1] x [0, 0.5]
    net = ThermalPINNNetwork(in_dim=2, out_dim=1, hidden_dim=32, depth=3, use_fourier=True, fourier_features=16, key=key)

    def exact_fn(pt):
        x, t = pt[0], pt[1]
        return jnp.sin(jnp.pi * x) * jnp.exp(-alpha * (jnp.pi**2) * t)

    # Collocation grid
    x_grid = jnp.linspace(0.0, 1.0, 15)
    t_grid = jnp.linspace(0.0, 0.5, 10)
    X, T = jnp.meshgrid(x_grid, t_grid)
    pts = jnp.stack([X.ravel(), T.ravel()], axis=-1)

    # Initial condition pts (t=0)
    ic_pts = jnp.stack([x_grid, jnp.zeros_like(x_grid)], axis=-1)
    ic_vals = jnp.sin(jnp.pi * x_grid)[:, None]

    # Boundary condition pts (x=0, x=1)
    bc_pts = jnp.concatenate([
        jnp.stack([jnp.zeros_like(t_grid), t_grid], axis=-1),
        jnp.stack([jnp.ones_like(t_grid), t_grid], axis=-1)
    ], axis=0)
    bc_vals = jnp.zeros((bc_pts.shape[0], 1))

    def pde_res_fn(m):
        def single_res(pt):
            x, t = pt[0], pt[1]
            dT_dt = jax.grad(lambda tau: m(jnp.array([x, tau]))[0])(t)
            d2T_dx2 = jax.jvp(lambda s: jax.grad(lambda p: m(jnp.array([p, t]))[0])(s), (x,), (1.0,))[1]
            return dT_dt - alpha * d2T_dx2
        return jax.vmap(single_res)(pts)

    def loss_fn(m):
        loss, _ = composite_pinn_loss(m, pde_res_fn, ic_pts, ic_vals, bc_pts, bc_vals)
        return loss

    trained_net, _ = train_pinn_adam(net, loss_fn, n_steps=600, lr=5e-3)

    # Evaluation on dense test set
    x_test = jnp.linspace(0.1, 0.9, 20)
    t_test = jnp.linspace(0.05, 0.45, 10)
    X_te, T_te = jnp.meshgrid(x_test, t_test)
    test_pts = jnp.stack([X_te.ravel(), T_te.ravel()], axis=-1)

    pred = jax.vmap(trained_net)(test_pts)[:, 0]
    true = jax.vmap(exact_fn)(test_pts)

    l2_rel_err = jnp.linalg.norm(pred - true) / jnp.linalg.norm(true)
    assert l2_rel_err < 0.015, f"Analytic 1D heat L2 relative error {float(l2_rel_err):.4f} exceeded 1.5% acceptance threshold!"
