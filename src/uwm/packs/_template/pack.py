"""Domain Pack Skeleton Template.

This module provides a fully documented skeleton template implementing the
DomainPack protocol. Use this template when authoring new domain packs
(e.g., robotic arm, quadrotor, reactor, heat exchanger).
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from uwm.core.domain import DesignSpaceSpec, DomainPack
from uwm.core.state import StateSpec, WorldState


class TemplateState(eqx.Module):
    """Domain-specific auxiliary state fields embedded in WorldState.aux."""

    step_count: int
    health_index: Float[Array, "1"]
    custom_field: Float[Array, "3"]


class TemplateStateSpec:
    """StateSpec protocol implementation fixing WorldState shapes for this pack."""

    pos_dim: int = 3
    vel_dim: int = 3
    geom_dim: int = 16
    bnd_dim: int = 4
    act_dim: int = 2
    aux_tree_def: Any = None

    def make_initial_state(
        self,
        key: PRNGKeyArray,
        config: dict[str, Any] | None = None,
    ) -> WorldState:
        """Create a deterministic initial WorldState for a scenario."""
        pos = jnp.zeros(self.pos_dim, dtype=jnp.float32)
        vel = jnp.zeros(self.vel_dim, dtype=jnp.float32)

        aux = TemplateState(
            step_count=0,
            health_index=jnp.array([1.0], dtype=jnp.float32),
            custom_field=jnp.zeros(3, dtype=jnp.float32),
        )

        return WorldState(
            position=pos,
            velocity=vel,
            energy_temp=jnp.array([0.0, 300.0], dtype=jnp.float32),
            geometry_latent=jnp.zeros(self.geom_dim, dtype=jnp.float32),
            material_props=jnp.array([1e6, 10.0, 0.0], dtype=jnp.float32),
            boundary_params=jnp.zeros(self.bnd_dim, dtype=jnp.float32),
            control_action=jnp.zeros(self.act_dim, dtype=jnp.float32),
            surprise_metric=jnp.zeros(1, dtype=jnp.float32),
            aux=aux,
            time=jnp.zeros(1, dtype=jnp.float32),
            mode=1,
        )

    def validate_state(self, state: WorldState) -> bool:
        """Verify state array shapes and ensure no NaNs/Infs."""
        return (
            state.position.shape == (self.pos_dim,)
            and not bool(jnp.any(jnp.isnan(state.position)))
            and state.velocity.shape == (self.vel_dim,)
        )


class TemplatePack(DomainPack):
    """Template DomainPack implementation.

    All 8 protocol methods are implemented below with full type annotations.
    """

    name: str = "template_pack"
    state_spec: StateSpec = TemplateStateSpec()
    inactive_layers: dict[str, str] = {}  # Document inactive layers if any

    _design_space: DesignSpaceSpec

    def __init__(self) -> None:
        dim = 20
        lower = jnp.full((dim,), -1.0, dtype=jnp.float32)
        upper = jnp.full((dim,), 1.0, dtype=jnp.float32)
        self._design_space = DesignSpaceSpec(
            dim=dim,
            lower=lower,
            upper=upper,
            geom_latent_slice=slice(4, 20),
            mass_budget=15.0,
            min_wall_thickness=0.002,
            description=[f"param_{i}" for i in range(4)] + [f"z_{i}" for i in range(16)],
        )

    @property
    def design_space(self) -> DesignSpaceSpec:
        """Returns bounds, SDF slice, and manufacturability constraints."""
        return self._design_space

    def dynamics(
        self,
        state: WorldState,
        action: Float[Array, "act_dim"],
        params: dict[str, Any],
        t: float,
    ) -> WorldState:
        """Right-hand side: returns dstate/dt. Pure and differentiable."""
        d_pos = state.velocity
        d_vel = -0.1 * state.velocity + action[:3] if action.shape[0] >= 3 else -0.1 * state.velocity
        d_state = eqx.tree_at(lambda s: s.position, state, d_pos)
        d_state = eqx.tree_at(lambda s: s.velocity, d_state, d_vel)
        return d_state

    def constraints(
        self,
        state: WorldState,
        action: Float[Array, "act_dim"],
        params: dict[str, Any],
    ) -> dict[str, Float[Array, ""]]:
        """Returns dict of named scalar constraint values g_i(x, u) <= 0."""
        return {
            "pos_limit": jnp.linalg.norm(state.position) - 10.0,
            "vel_limit": jnp.linalg.norm(state.velocity) - 5.0,
        }

    def objectives(
        self,
        state: WorldState,
        trajectory: Any,
        params: dict[str, Any],
    ) -> dict[str, Float[Array, ""]]:
        """Returns named scalar objectives to minimize."""
        return {
            "tracking_error": jnp.sum(state.position**2),
            "energy_consumption": jnp.sum(state.control_action**2),
        }

    def scenario_sampler(
        self,
        key: PRNGKeyArray,
        n: int,
    ) -> list[dict[str, Any]]:
        """Returns n randomized scenario parameter dicts."""
        k1, k2 = jax.random.split(key)
        noise = jax.random.normal(k1, (n, 2))
        return [
            {"ambient_temp": 300.0 + float(noise[i, 0]) * 10.0, "drag_coeff": 0.1 + abs(float(noise[i, 1])) * 0.05}
            for i in range(n)
        ]

    def oracle(
        self,
        design_vec: Float[Array, "design_dim"],
        scenario: dict[str, Any],
        key: PRNGKeyArray,
    ) -> dict[str, Any]:
        """Higher-fidelity ground truth simulator."""
        return {
            "tracking_error": float(jnp.sum(design_vec[:4] ** 2) * 0.1),
            "energy_consumption": 0.05,
        }

    @property
    def renderers(self) -> dict[str, Any]:
        """Visualization hooks for Layer 11 reports."""
        return {}
