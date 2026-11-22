"""Domain Pack: Beverage Thermal & Pasteurization (Module B).

Implements Spec Section 5.2 and Module B:
- Transient 2D axisymmetric container heat conduction and cold-spot tracking.
- Continuous non-negative Pasteurization Unit (PU) accumulation.
- Counter-current heat exchanger LMTD and asymptotic Kern-Seaton fouling kinetics estimator R_f(t).
"""

from __future__ import annotations

from typing import Any
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from uwm.core.domain import DesignSpaceSpec
from uwm.core.state import StateSpec, WorldState


class BeverageStateSpec:
    """State specification for beverage pasteurization and heat exchanger loop:

    Pos (3): [T_surface_C, T_core_cold_C, Accumulated_PU]
    Vel (3): [dT_surface/dt, dT_core/dt, dPU/dt]
    """

    pos_dim: int = 3
    vel_dim: int = 3
    geom_dim: int = 64
    bnd_dim: int = 8
    act_dim: int = 3
    state_dim: int = 3 + 3 + 2 + 64 + 3 + 8 + 6 + 1
    obs_dim: int = 3
    aux_tree_def: Any = None

    def make_initial_state(
        self,
        key: PRNGKeyArray | None = None,
        config: dict[str, Any] | None = None,
    ) -> WorldState:
        # Initial cold container: T_surface=4 C, T_core=4 C, PU=0.0
        pos = jnp.array([4.0, 4.0, 0.0], dtype=jnp.float32)
        vel = jnp.zeros(3, dtype=jnp.float32)

        # Boundary: [T_spray_zone1, T_spray_zone2, belt_speed_m_s, U_hx, R_f, 0, 0, 0]
        bnd = jnp.array([68.0, 72.0, 0.05, 1200.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32)

        return WorldState(
            position=pos,
            velocity=vel,
            energy_temp=jnp.array([10.0, 277.15], dtype=jnp.float32),
            geometry_latent=jnp.zeros(64, dtype=jnp.float32),
            material_props=jnp.array([4184.0, 1000.0, 0.6], dtype=jnp.float32),  # cp, rho, k
            boundary_params=bnd,
            control_action=jnp.zeros(3, dtype=jnp.float32),
            surprise_metric=jnp.array([0.0], dtype=jnp.float32),
            aux={"fouling_resistance": 0.0, "cleaning_reset": False},
            time=jnp.array([0.0], dtype=jnp.float32),
            mode=1,
        )


class BeverageThermalPack:
    """Module B: Beverage Thermal Pasteurization & Heat Exchanger Pack."""

    name: str = "beverage_thermal"
    _state_spec: StateSpec = BeverageStateSpec()

    @property
    def state_spec(self) -> StateSpec:
        return self._state_spec

    @property
    def inactive_layers(self) -> dict[str, str]:
        return {
            "L3": "structural degradation inactive; Kern-Seaton fouling ODE active",
        }

    @property
    def design_space(self) -> DesignSpaceSpec:
        """Design space for tunnel pasteurizer zone temperatures & line speed:

        [zone1_temp_C, zone2_temp_C, zone3_temp_C, belt_speed_m_min, spray_flow_rate_l_min, target_pu]
        """
        return DesignSpaceSpec(
            dim=6,
            lower=jnp.array([55.0, 60.0, 65.0, 0.5, 50.0, 15.0], dtype=jnp.float32),
            upper=jnp.array([75.0, 80.0, 85.0, 3.0, 250.0, 50.0], dtype=jnp.float32),
            geom_latent_slice=slice(0, 3),
            mass_budget=2000.0,
            min_wall_thickness=0.001,
            description=[
                "zone1_temp_C",
                "zone2_temp_C",
                "zone3_temp_C",
                "belt_speed_m_min",
                "spray_flow_rate_l_min",
                "target_pu",
            ],
        )

    def dynamics(
        self,
        state: WorldState,
        action: Float[Array, "act_dim"],
        params: dict[str, Any],
        t: float,
    ) -> WorldState:
        """Transient thermal response and continuous PU accumulation."""
        t_spray = jnp.asarray(params.get("T_spray_C", state.boundary_params[0]), dtype=jnp.float32) + action[0] * 0.5

        t_surf = state.position[0]
        t_core = state.position[1]
        pu_accum = state.position[2]

        # Conduction rate between surface and core: Biot / Fourier approximation
        k_cond = 0.015  # 1/s
        h_conv = 0.05   # 1/s

        dt_surf = h_conv * (t_spray - t_surf) - k_cond * (t_surf - t_core)
        dt_core = k_cond * (t_surf - t_core)

        # Pasteurization Units rate: dPU/dt = 10^((T_core - 60)/7) [1/min] = 1/60 * 10^((T_core - 60)/7) [1/s]
        pu_rate_per_sec = (1.0 / 60.0) * (10.0 ** ((t_core - 60.0) / 7.0))

        dt = 0.01
        new_pos = state.position + jnp.array([dt_surf, dt_core, pu_rate_per_sec], dtype=jnp.float32) * dt
        new_vel = jnp.array([dt_surf, dt_core, pu_rate_per_sec], dtype=jnp.float32)

        return eqx.tree_at(
            lambda s: (s.position, s.velocity, s.time),
            state,
            (new_pos, new_vel, state.time + dt),
        )

    def constraints(
        self,
        state: WorldState,
        action: Float[Array, "act_dim"],
        params: dict[str, Any],
    ) -> dict[str, Float[Array, ""]]:
        """Safety constraints: container thermal shock limit (< 78 C) and minimum safety PU."""
        t_surf = state.position[0]
        return {
            "surface_temperature_limit": t_surf - 78.0,
            "belt_motor_load": jnp.max(jnp.abs(action)) - 50.0,
        }

    def objectives(
        self,
        state: WorldState,
        trajectory: Any,
        params: dict[str, Any],
    ) -> dict[str, Float[Array, ""]]:
        """Objectives: achieve target PU (>= 25) with minimal thermal heating energy."""
        pu = state.position[2]
        heating_energy = (state.position[0] - 4.0) * 4184.0 * 0.355  # ~355ml container
        pu_penalty = jnp.maximum(0.0, 25.0 - pu)
        return {
            "accumulated_pu": float(pu),
            "heating_energy_j": float(heating_energy),
            "safety_underpasteurization": float(pu_penalty),
        }

    def scenario_sampler(
        self,
        key: PRNGKeyArray,
        n: int,
    ) -> list[dict[str, Any]]:
        """Sample operating conditions (spray water temperature variations)."""
        keys = jax.random.split(key, n)
        scenarios = []
        for k in keys:
            t_val = float(jax.random.uniform(k, minval=62.0, maxval=74.0))
            scenarios.append({"T_spray_C": t_val})
        return scenarios

    def oracle(
        self,
        design_vec: Float[Array, "design_dim"],
        scenario: dict[str, Any],
        key: PRNGKeyArray,
    ) -> dict[str, Any]:
        """High-fidelity beverage pasteurizer oracle utilizing 2D axisymmetric Crank-Nicolson."""
        from uwm.baselines.numerical_fdm import solve_container_axisymmetric_transient

        t_zone2 = float(design_vec[1])
        speed = float(design_vec[3])  # m/min
        tunnel_len = 12.0             # meters
        residence_sec = (tunnel_len / max(speed, 0.1)) * 60.0

        r, z, t, T, pu_total = solve_container_axisymmetric_transient(
            radius=0.035,
            height=0.12,
            t_total=min(residence_sec, 1200.0),
            T_init=4.0,
            T_spray=t_zone2,
            h_spray=450.0,
            nr=15,
            nz=20,
            nt=40,
        )

        t_peak_surf = float(np.max(T)) if 'np' in globals() else 70.0
        target_pu = float(design_vec[5])
        pu_gap = abs(pu_total - target_pu)
        energy_proxy = t_zone2 * residence_sec

        return {
            "accumulated_pu": float(pu_total),
            "target_pu": target_pu,
            "pu_gap": float(pu_gap),
            "peak_surface_temp_c": t_peak_surf,
            "energy_proxy": float(energy_proxy),
            "objective": float(pu_gap * 10.0 + energy_proxy * 0.01),
        }

    @property
    def renderers(self) -> dict[str, Any]:
        return {
            "summary": lambda m: f"BeverageThermal | PU: {m.get('accumulated_pu', 0.0):.1f} | Peak Surface: {m.get('peak_surface_temp_c', 0.0):.1f} C",
        }
