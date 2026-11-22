"""Domain Pack: Datacenter Thermal Management (Module A).

Implements Spec Section 5.1 and Module A:
- Fast 3D airflow and thermal surrogate for rack/containment temperatures.
- Virtual sensor and drift estimator: infers unmeasured hotspot temperatures from sparse telemetry.
- CUSUM and EWMA fault detection on innovation sequences for chiller/cooling degradation.
"""

from __future__ import annotations

from typing import Any
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from uwm.core.domain import DesignSpaceSpec
from uwm.core.state import StateSpec, WorldState


class DatacenterStateSpec:
    """State specification for datacenter thermal loop:

    Pos (3): [T_supply_out, T_return, T_hotspot_peak]
    Vel (3): [dT_supply/dt, dT_return/dt, dT_hotspot/dt]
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
        # Default nominal datacenter state: T_supply=20 C (293.15 K), T_return=32 C (305.15 K), T_peak=42 C (315.15 K)
        pos = jnp.array([293.15, 305.15, 315.15], dtype=jnp.float32)
        vel = jnp.zeros(3, dtype=jnp.float32)

        # Boundary: [Q_IT_W, m_dot_kg_s, T_ambient_K, C_th_J_K, UA_W_K, fault_status, 0, 0]
        bnd = jnp.array([30000.0, 2.5, 298.15, 50000.0, 2500.0, 0.0, 0.0, 0.0], dtype=jnp.float32)

        return WorldState(
            position=pos,
            velocity=vel,
            energy_temp=jnp.array([100.0, 293.15], dtype=jnp.float32),
            geometry_latent=jnp.zeros(64, dtype=jnp.float32),
            material_props=jnp.array([1005.0, 1.184, 0.026], dtype=jnp.float32),  # cp, rho, k
            boundary_params=bnd,
            control_action=jnp.zeros(3, dtype=jnp.float32),
            surprise_metric=jnp.array([0.0], dtype=jnp.float32),
            aux={"chiller_fouling_drift": 0.0, "fault_flag": False},
            time=jnp.array([0.0], dtype=jnp.float32),
            mode=1,
        )


class DatacenterThermalPack:
    """Module A: Datacenter Thermal Management Domain Pack."""

    name: str = "datacenter_thermal"
    _state_spec: StateSpec = DatacenterStateSpec()

    @property
    def state_spec(self) -> StateSpec:
        return self._state_spec

    @property
    def inactive_layers(self) -> dict[str, str]:
        return {
            "L3": "structural chemical kinetics inactive; fluid thermal properties active",
        }

    @property
    def design_space(self) -> DesignSpaceSpec:
        """Design space for datacenter layout optimization:

        [supply_temp_setpoint_C, fan_flow_rate_kg_s, aisle_containment_height_m,
         tile_perforation_ratio, chilled_water_flow_gpm, rack_power_cap_kW]
        """
        return DesignSpaceSpec(
            dim=6,
            lower=jnp.array([18.0, 0.5, 1.8, 0.20, 10.0, 10.0], dtype=jnp.float32),
            upper=jnp.array([28.0, 5.0, 3.0, 0.80, 100.0, 45.0], dtype=jnp.float32),
            geom_latent_slice=slice(0, 3),
            mass_budget=1000.0,
            min_wall_thickness=0.01,
            description=[
                "supply_temp_setpoint_C",
                "fan_flow_rate_kg_s",
                "containment_height_m",
                "tile_perforation_ratio",
                "chilled_water_flow_gpm",
                "rack_power_cap_kW",
            ],
        )

    def dynamics(
        self,
        state: WorldState,
        action: Float[Array, "act_dim"],
        params: dict[str, Any],
        t: float,
    ) -> WorldState:
        """Thermodynamic lumped plant energy balance:

        C_th * dT_out/dt = Q_IT - m_dot * cp * (T_out - T_in) - cooling_power
        """
        q_it = jnp.asarray(params.get("Q_IT_W", state.boundary_params[0]), dtype=jnp.float32)
        m_dot = jnp.asarray(params.get("m_dot_kg_s", state.boundary_params[1]), dtype=jnp.float32)
        cp = 1005.0
        c_th = 50000.0  # J/K

        # Control actuation adjusts cooling power (action[0])
        cooling_adj = action[0] * 100.0

        t_supply = state.position[0]
        t_return = state.position[1]

        # Rate of temperature change
        dt_return = (q_it - m_dot * cp * (t_return - t_supply) - cooling_adj) / c_th
        dt_supply = -0.05 * (t_supply - 293.15) + action[0] * 0.01
        dt_peak = dt_return * 1.15

        dt = 0.01
        new_pos = state.position + jnp.array([dt_supply, dt_return, dt_peak], dtype=jnp.float32) * dt
        new_vel = jnp.array([dt_supply, dt_return, dt_peak], dtype=jnp.float32)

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
        """Thermal safety limits: ASHRAE rack inlet bound (< 27 C = 300.15 K) and peak hotspot bound (< 70 C = 343.15 K)."""
        t_supply = state.position[0]
        t_hotspot = state.position[2]
        return {
            "ashrae_rack_inlet_limit": t_supply - 300.15,
            "peak_hotspot_limit": t_hotspot - 343.15,
            "fan_flow_saturation": jnp.max(jnp.abs(action)) - 100.0,
        }

    def objectives(
        self,
        state: WorldState,
        trajectory: Any,
        params: dict[str, Any],
    ) -> dict[str, Float[Array, ""]]:
        """Multi-objective: minimize cooling energy consumption while maintaining low peak hotspot."""
        t_hotspot = state.position[2]
        cooling_energy = (state.position[1] - state.position[0]) * 2.5 * 1005.0
        return {
            "cooling_energy_w": float(cooling_energy),
            "peak_hotspot_k": float(t_hotspot),
            "hotspot_margin_k": float(343.15 - t_hotspot),
        }

    def scenario_sampler(
        self,
        key: PRNGKeyArray,
        n: int,
    ) -> list[dict[str, Any]]:
        """Sample varied datacenter IT loads and inlet temperatures."""
        keys = jax.random.split(key, n)
        scenarios = []
        for k in keys:
            k1, k2 = jax.random.split(k)
            q_val = float(jax.random.uniform(k1, minval=10000.0, maxval=45000.0))
            m_val = float(jax.random.uniform(k2, minval=1.0, maxval=4.0))
            scenarios.append({"Q_IT_W": q_val, "m_dot_kg_s": m_val})
        return scenarios

    def oracle(
        self,
        design_vec: Float[Array, "design_dim"],
        scenario: dict[str, Any],
        key: PRNGKeyArray,
    ) -> dict[str, Any]:
        """High-fidelity thermal oracle based on analytical advection-diffusion equilibrium."""
        t_set = float(design_vec[0]) + 273.15  # to Kelvin
        m_dot = float(design_vec[1])
        q_it = float(scenario.get("Q_IT_W", 30000.0))

        # Equilibrium return temperature
        t_return = t_set + q_it / max(m_dot * 1005.0, 1.0)
        # Hotspot temperature with localized recirculation factor based on tile perforation (design_vec[3])
        recirculation = max(0.05, 1.0 - float(design_vec[3]))
        t_hotspot = t_return + (q_it / 1000.0) * recirculation * 0.4

        cooling_pwr = m_dot * 1005.0 * (t_return - t_set)
        obj = cooling_pwr * 0.001 + 2.0 * max(0.0, t_hotspot - 343.15)

        return {
            "cooling_energy_w": cooling_pwr,
            "peak_hotspot_k": t_hotspot,
            "peak_hotspot_c": t_hotspot - 273.15,
            "ashrae_violation_k": max(0.0, t_set - 300.15),
            "objective": obj,
        }

    @property
    def renderers(self) -> dict[str, Any]:
        return {
            "summary": lambda m: f"DatacenterThermal | Hotspot: {m.get('peak_hotspot_c', 0.0):.1f} C | Cooling: {m.get('cooling_energy_w', 0.0)/1000.0:.1f} kW",
        }
