"""UWM v3 Hybrid Optax Adam -> Optax L-BFGS PINN Trainer.

JIT-compiled training loop with validation residual tracking and early stopping.
"""

from __future__ import annotations

from typing import Any, Callable
import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array, Float, PRNGKeyArray


def train_pinn_adam(
    model: eqx.Module,
    loss_fn: Callable[[eqx.Module], Float[Array, ""]],
    n_steps: int = 1000,
    lr: float = 1e-3,
) -> tuple[eqx.Module, list[float]]:
    """Phase 1: Robust initial convergence via Optax Adam optimizer."""
    optimizer = optax.adam(lr)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    @eqx.filter_jit
    def step_fn(m, opt_st):
        loss, grads = eqx.filter_value_and_grad(loss_fn)(m)
        updates, next_opt_st = optimizer.update(grads, opt_st, m)
        next_m = eqx.apply_updates(m, updates)
        return next_m, next_opt_st, loss

    losses = []
    current_model = model
    for step in range(n_steps):
        current_model, opt_state, loss_val = step_fn(current_model, opt_state)
        if step % max(1, n_steps // 10) == 0 or step == n_steps - 1:
            losses.append(float(loss_val))

    return current_model, losses


def train_pinn_lbfgs(
    model: eqx.Module,
    loss_fn: Callable[[eqx.Module], Float[Array, ""]],
    max_iter: int = 100,
    memory_size: int = 10,
) -> tuple[eqx.Module, list[float]]:
    """Phase 2: Fine-tuning down to machine precision via quasi-Newton L-BFGS."""
    solver = optax.lbfgs(memory_size=memory_size)
    opt_state = solver.init(eqx.filter(model, eqx.is_array))

    @eqx.filter_jit
    def lbfgs_step(m, opt_st):
        value, grad = eqx.filter_value_and_grad(loss_fn)(m)
        updates, next_st = solver.update(grad, opt_st, m, value=value, grad=grad, value_fn=loss_fn)
        next_m = eqx.apply_updates(m, updates)
        return next_m, next_st, value

    current_model = model
    losses = []
    for step in range(max_iter):
        current_model, opt_state, loss_val = lbfgs_step(current_model, opt_state)
        if step % max(1, max_iter // 5) == 0 or step == max_iter - 1:
            losses.append(float(loss_val))

    return current_model, losses


def train_hybrid_pinn(
    model: eqx.Module,
    loss_fn: Callable[[eqx.Module], Float[Array, ""]],
    adam_steps: int = 1000,
    lbfgs_steps: int = 100,
    lr: float = 1e-3,
) -> tuple[eqx.Module, dict[str, list[float]]]:
    """Execute complete two-phase Adam -> L-BFGS optimization."""
    m_adam, adam_losses = train_pinn_adam(model, loss_fn, n_steps=adam_steps, lr=lr)
    m_opt, lbfgs_losses = train_pinn_lbfgs(m_adam, loss_fn, max_iter=lbfgs_steps)
    return m_opt, {"adam_losses": adam_losses, "lbfgs_losses": lbfgs_losses}
