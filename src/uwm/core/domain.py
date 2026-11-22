from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from uwm.core.state import StateSpec, WorldState


@dataclass
class DesignSpaceSpec:
    """Bounds and metadata for the design vector used by Layer 9."""

    dim: int
    lower: Float[Array, "design_dim"]  # lower bounds
    upper: Float[Array, "design_dim"]  # upper bounds
    geom_latent_slice: slice  # which indices correspond to DeepSDF latent
    mass_budget: float  # kg
    min_wall_thickness: float  # meters
    description: list[str]  # human-readable name per dimension


@runtime_checkable
class DomainPack(Protocol):
    """DomainPack protocol: all 8 methods required by spec Section 1.

    Layers and the design loop talk ONLY to this protocol, making the engine reusable across domains.
    """

    @property
    def name(self) -> str:
        """Name of the domain pack (e.g. 'asteroid_sampler', 'trading_sim')."""
        ...

    @property
    def state_spec(self) -> StateSpec:
        """Return the StateSpec that fixes WorldState shapes for this domain."""
        ...

    @property
    def inactive_layers(self) -> dict[str, str]:
        """Declared inactive layers with documented reasons (e.g. {'L3': 'no material degradation in finance'})."""
        ...

    def dynamics(
        self,
        state: WorldState,
        action: Float[Array, "act_dim"],
        params: dict[str, Any],
        t: float,
    ) -> WorldState:
        """Right-hand side: returns dstate/dt (or next_state).

        Must be pure, JAX-differentiable, and free of Python control flow on traced values.
        """
        ...

    def constraints(
        self,
        state: WorldState,
        action: Float[Array, "act_dim"],
        params: dict[str, Any],
    ) -> dict[str, Float[Array, ""]]:
        """Returns dict of named scalar constraint values g_i(x, u). Feasible iff all g_i <= 0."""
        ...

    def objectives(
        self,
        state: WorldState,
        trajectory: Any,  # sequence or batched WorldState
        params: dict[str, Any],
    ) -> dict[str, Float[Array, ""]]:
        """Returns named scalar objectives to minimize (negative reward)."""
        ...

    def scenario_sampler(
        self,
        key: PRNGKeyArray,
        n: int,
    ) -> list[dict[str, Any]]:
        """Returns n dicts of scenario parameters for domain randomization."""
        ...

    @property
    def design_space(self) -> DesignSpaceSpec:
        """Returns bounds, SDF family tag, and manufacturability constraints for the design vector."""
        ...

    def oracle(
        self,
        design_vec: Float[Array, "design_dim"],
        scenario: dict[str, Any],
        key: PRNGKeyArray,
    ) -> dict[str, Any]:
        """Higher-fidelity ground truth simulator.

        Returns metrics dict with same keys as objectives().
        """
        ...

    @property
    def renderers(self) -> dict[str, Any]:
        """Dict of callables: {'mesh': fn, 'trajectory': fn, 'summary': fn}."""
        ...
