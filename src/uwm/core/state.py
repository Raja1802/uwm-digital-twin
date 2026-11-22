from __future__ import annotations

from typing import Any, Protocol, runtime_checkable
import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray


class WorldState(eqx.Module):
    """Immutable JAX PyTree shared by all layers.

    All fields are JAX arrays; shapes are defined by the domain pack's StateSpec.
    """

    # Kinematic
    position: Float[Array, "pos_dim"]  # e.g. (3,) m or (n_assets,)
    velocity: Float[Array, "vel_dim"]  # e.g. (3,) m/s
    energy_temp: Float[Array, "2"]  # [kinetic_energy J, temperature K]

    # Geometry
    geometry_latent: Float[Array, "geom_dim"]  # DeepSDF latent z, e.g. (64,)

    # Material
    material_props: Float[Array, "3"]  # [stiffness Pa, conductivity W/mK, degradation_factor]

    # Environment
    boundary_params: Float[Array, "bnd_dim"]  # [grav_mu, drag_coeff, stress_lim Pa, temp_lim K, ...]

    # Control
    control_action: Float[Array, "act_dim"]  # actuator commands

    # Epistemic
    surprise_metric: Float[Array, "1"]  # normalized innovation squared + ensemble disagreement

    # Domain-specific
    aux: Any  # domain PyTree; opaque to core layers

    # Metadata (static/traced)
    time: Float[Array, "1"]  # simulation time [s]
    mode: int  # 0=shadow, 1=live, 2=counterfactual


@runtime_checkable
class StateSpec(Protocol):
    """Protocol that each DomainPack must satisfy to fix WorldState shapes."""

    pos_dim: int
    vel_dim: int
    geom_dim: int
    bnd_dim: int
    act_dim: int
    aux_tree_def: Any  # jax.tree_util.PyTreeDef or None

    def make_initial_state(
        self,
        key: PRNGKeyArray,
        config: dict[str, Any] | None = None,
    ) -> WorldState: ...

    def validate_state(self, state: WorldState) -> bool: ...
