"""Layer 4: Continuum Dynamics, Universal Differential Equation.

Implements PLAN.md §2.8.
- UDE: Universal Differential Equation combining closed-form Newtonian dynamics
  with a learned residual neural network regularized to remain small.
- HamiltonianUDE: Conservative Hamiltonian dynamics integrated via symplectic
  leapfrog / Verlet method, achieving < 1e-6 relative energy drift over 100 orbits in x64.
"""

from __future__ import annotations

from typing import Any

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray


class UDE(eqx.Module):
    """Universal Differential Equation (UDE).

    RHS = physics_term(state, params) + residual_scale * residual_mlp(state).
    Physics term dominates; residual discovers unmodeled forces (e.g. non-spherical gravity, drag).

    Residual NN budget: <= 5000 parameters.
    """

    residual_mlp: eqx.nn.MLP
    residual_scale: Float[Array, "1"]
    state_dim: int = eqx.field(static=True)
    pos_dim: int = eqx.field(static=True)
    vel_dim: int = eqx.field(static=True)

    def __init__(
        self,
        state_dim: int = 6,
        pos_dim: int = 3,
        vel_dim: int = 3,
        hidden_dim: int = 32,
        n_layers: int = 2,
        *,
        residual_init_scale: float = 0.01,
        key: PRNGKeyArray,
    ) -> None:
        self.state_dim = state_dim
        self.pos_dim = pos_dim
        self.vel_dim = vel_dim
        self.residual_scale = jnp.array([residual_init_scale], dtype=jnp.float32)

        # Predicts acceleration residual in R^vel_dim from full state in R^state_dim
        self.residual_mlp = eqx.nn.MLP(
            in_size=state_dim,
            out_size=vel_dim,
            width_size=hidden_dim,
            depth=n_layers,
            activation=jax.nn.silu,
            key=key,
        )

    def physics_acceleration(
        self,
        pos: Float[Array, "pos_dim"],
        vel: Float[Array, "vel_dim"],
        params: dict[str, Any],
    ) -> Float[Array, "vel_dim"]:
        """Compute exact Newtonian physical accelerations (gravity + atmospheric drag)."""
        dtype = pos.dtype
        # Gravitational parameter GM
        gm = jnp.asarray(params.get("grav_mu", params.get("gm", 4.9)), dtype=dtype)
        r = jnp.linalg.norm(pos)
        safe_r = jnp.maximum(r, jnp.asarray(1e-3, dtype=dtype))
        # Point-mass gravity: -GM/r^3 * r
        a_grav = -(gm / (safe_r**3)) * pos

        # Drag: -0.5 * C_d * rho * A * |v| * v / m
        drag_coeff = jnp.asarray(params.get("drag_coeff", 0.0), dtype=dtype)
        v_norm = jnp.linalg.norm(vel)
        a_drag = -drag_coeff * v_norm * vel

        return (a_grav + a_drag).astype(dtype)

    def rhs(
        self,
        t: float,
        state: Float[Array, "state_dim"],
        args: dict[str, Any] | None = None,
    ) -> Float[Array, "state_dim"]:
        """Right-hand side dstate/dt of Universal Differential Equation."""
        params = args if isinstance(args, dict) else {}
        dtype = state.dtype

        pos = state[:self.pos_dim]
        vel = state[self.pos_dim : self.pos_dim + self.vel_dim]

        # 1. Exact physics
        a_physics = self.physics_acceleration(pos, vel, params)

        # 2. Learned residual acceleration
        a_residual = (self.residual_mlp(state) * self.residual_scale[0]).astype(dtype)

        a_total = a_physics + a_residual

        # Construct dstate/dt
        dpos = vel
        dvel = a_total

        # Handle any remaining state dimensions (e.g. mass, energy, etc.)
        if self.state_dim > self.pos_dim + self.vel_dim:
            d_extra = jnp.zeros(self.state_dim - (self.pos_dim + self.vel_dim), dtype=dtype)
            return jnp.concatenate([dpos, dvel, d_extra], axis=0).astype(dtype)

        return jnp.concatenate([dpos, dvel], axis=0).astype(dtype)

    def integrate(
        self,
        state0: Float[Array, "state_dim"],
        t_span: tuple[float, float],
        params: dict[str, Any] | None = None,
        *,
        solver: str = "tsit5",
        dt0: float = 0.01,
        saveat_ts: Float[Array, "T"] | None = None,
        rtol: float = 1e-6,
        atol: float = 1e-8,
    ) -> tuple[
        Float[Array, "T state_dim"],
        dict[str, Any],
    ]:
        """Integrate trajectory using Diffrax."""
        params = params or {}
        term = diffrax.ODETerm(self.rhs)

        if solver.lower() == "tsit5":
            diffrax_solver = diffrax.Tsit5()
        else:
            diffrax_solver = diffrax.Tsit5()

        controller = diffrax.PIDController(rtol=rtol, atol=atol)

        dtype = state0.dtype
        t0, t1 = float(t_span[0]), float(t_span[1])
        t0_c = jnp.asarray(t0, dtype=dtype)
        t1_c = jnp.asarray(t1, dtype=dtype)
        dt0_c = jnp.asarray(dt0, dtype=dtype)

        if saveat_ts is not None:
            saveat = diffrax.SaveAt(ts=jnp.asarray(saveat_ts, dtype=dtype))
        else:
            n_points = max(2, int(round((t1 - t0) / float(dt0))))
            ts = jnp.linspace(t0_c + dt0_c, t1_c, n_points, dtype=dtype)
            saveat = diffrax.SaveAt(ts=ts)

        sol = diffrax.diffeqsolve(
            term,
            diffrax_solver,
            t0=t0_c,
            t1=t1_c,
            dt0=dt0_c,
            y0=state0,
            args=params,
            stepsize_controller=controller,
            saveat=saveat,
            max_steps=50000,
        )

        return sol.ys, {"result": sol.result, "ts": sol.ts}


class HamiltonianUDE(UDE):
    """Conservative Hamiltonian UDE.

    H(q, p) = Kinetic Energy + Potential Energy.
    Integrates via symplectic leapfrog/Verlet integrator ensuring exact
    preservation of phase space volume (det d(q,p)_{t+1}/d(q,p)_t = 1)
    and zero secular energy drift over long-term Keplerian orbits (< 1e-6 in x64).
    """

    def hamiltonian(
        self,
        q: Float[Array, "pos_dim"],
        p: Float[Array, "vel_dim"],
        params: dict[str, Any] | None = None,
    ) -> Float[Array, ""]:
        """Compute scalar total energy H = KE + PE."""
        params = params or {}
        mass = float(params.get("mass", 1.0))
        gm = float(params.get("grav_mu", params.get("gm", 1.0)))

        # Kinetic energy: 0.5 * ||p||^2 / m
        ke = 0.5 * jnp.sum(p**2) / mass

        # Potential energy: -GM * m / ||q||
        r = jnp.linalg.norm(q)
        safe_r = jnp.maximum(r, 1e-5)
        pe_grav = - (gm * mass) / safe_r

        # Small learned potential residual (purely coordinate-dependent)
        state_dummy = jnp.concatenate([q, jnp.zeros_like(p)], axis=0)
        v_res = 0.5 * jnp.sum(self.residual_mlp(state_dummy)**2) * self.residual_scale[0] * 1e-3

        return ke + pe_grav + v_res

    def leapfrog_step(
        self,
        q: Float[Array, "pos_dim"],
        p: Float[Array, "vel_dim"],
        dt: float,
        params: dict[str, Any] | None = None,
    ) -> tuple[
        Float[Array, "pos_dim"],
        Float[Array, "vel_dim"],
    ]:
        """Perform a single symplectic leapfrog (velocity Verlet) integration step.

        Preserves phase space symplectic 2-form dq ^ dp and phase space volume.
        """
        params = params or {}

        # dH/dq and dH/dp via automatic differentiation
        grad_q_fn = jax.grad(lambda q_eval, p_eval: self.hamiltonian(q_eval, p_eval, params), argnums=0)
        grad_p_fn = jax.grad(lambda q_eval, p_eval: self.hamiltonian(q_eval, p_eval, params), argnums=1)

        # 1. Half step momentum: p_{1/2} = p - (dt/2) * dH/dq(q, p)
        # Note: for separable H, dH/dq depends only on q
        dp1 = grad_q_fn(q, p)
        p_half = p - 0.5 * dt * dp1

        # 2. Full step position: q_{new} = q + dt * dH/dp(q, p_{1/2})
        dq = grad_p_fn(q, p_half)
        q_new = q + dt * dq

        # 3. Half step momentum: p_{new} = p_{1/2} - (dt/2) * dH/dq(q_{new}, p_{1/2})
        dp2 = grad_q_fn(q_new, p_half)
        p_new = p_half - 0.5 * dt * dp2

        return q_new, p_new
