"""Engine: WorldTwin master runtime binding Layers 1-8.

Implements PLAN.md §2.16.
- WorldTwin: eqx.Module holding all runtime layer instances.
- system_tick: JIT-compiled tick executing the 10-step assimilation and control pipeline.
- shadow_mode: Tracks telemetry stream passively with mode=0 (no actuation).
- counterfactual_rollout: Evaluates what-if trajectory rollouts.
- fault_inject: Applies simulated faults to WorldState via pure PyTree modification.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from uwm.core.domain import DomainPack
from uwm.core.state import WorldState
from uwm.layers.geometry_spatial import DeepSDF, EGNNEncoder
from uwm.layers.hierarchical_memory import EpisodicStore, PlanningLoop, ReflexLoop
from uwm.layers.kalman_observer import DifferentiableEKF, EnsembleEKF, JEPAEncoder
from uwm.layers.koopman_control import DeepKoopman, KoopmanLQR, KoopmanMPC
from uwm.layers.math_invariants import KANLayer, RuntimeGatekeeper
from uwm.layers.materials_chem import DegradationSurrogate, KineticsODE
from uwm.layers.physics_ude import HamiltonianUDE, UDE
from uwm.layers.symbolic_bridge import CommandParser, TelemetryParser


class WorldTwin(eqx.Module):
    """Binds Twin Layers 1-8 into a unified low-power world model engine.

    Parameter budget: <= 100,000 total runtime parameters.
    """

    # Layer 1
    kan: KANLayer
    gatekeeper: RuntimeGatekeeper

    # Layer 2
    egnn: EGNNEncoder
    sdf: DeepSDF

    # Layer 3
    degradation: DegradationSurrogate
    kinetics: KineticsODE

    # Layer 4
    ude: UDE

    # Layer 5
    jepa: JEPAEncoder
    ekf: DifferentiableEKF

    # Layer 6
    koopman: DeepKoopman
    lqr: KoopmanLQR
    mpc: KoopmanMPC

    # Layer 7
    reflex: ReflexLoop
    planning: PlanningLoop
    store: EpisodicStore

    # Layer 8 (parsers have no learned parameters)
    cmd_parser: Any = eqx.field(static=True)
    tel_parser: Any = eqx.field(static=True)
    pack: Any = eqx.field(static=True)

    def __init__(
        self,
        pack: DomainPack,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.pack = pack
        spec = pack.state_spec

        keys = jax.random.split(key, 12)
        # Layer 1 (<= 5k params)
        self.kan = KANLayer(in_dim=spec.pos_dim, out_dim=spec.act_dim, key=keys[0])
        self.gatekeeper = RuntimeGatekeeper(
            state_dim=spec.pos_dim + spec.vel_dim, act_dim=spec.act_dim, key=keys[1]
        )

        # Layer 2 (<= 40k params)
        self.egnn = EGNNEncoder(in_node_dim=4, hidden_dim=32, out_dim=16, n_layers=2, key=keys[2])
        self.sdf = DeepSDF(geom_dim=spec.geom_dim, hidden_dim=64, n_layers=3, key=keys[3])

        # Layer 3 (<= 10k params)
        self.degradation = DegradationSurrogate(env_dim=4, hidden_dim=32, key=keys[4])
        self.kinetics = KineticsODE(n_species=4, n_reactions=2, hidden_dim=24, key=keys[5])

        # Layer 4 (<= 5k params)
        self.ude = HamiltonianUDE(
            state_dim=spec.pos_dim + spec.vel_dim,
            pos_dim=spec.pos_dim,
            vel_dim=spec.vel_dim,
            hidden_dim=24,
            key=keys[6],
        )

        # Layer 5 (<= 15k params)
        self.jepa = JEPAEncoder(obs_dim=spec.pos_dim, latent_dim=16, hidden_dim=32, key=keys[7])
        self.ekf = DifferentiableEKF(
            state_dim=spec.pos_dim + spec.vel_dim, obs_dim=spec.pos_dim, key=keys[8]
        )

        # Layer 6 (<= 20k params)
        self.koopman = DeepKoopman(
            state_dim=spec.pos_dim + spec.vel_dim,
            koopman_dim=16,
            act_dim=spec.act_dim,
            hidden_dim=32,
            key=keys[9],
        )
        self.lqr = KoopmanLQR(self.koopman)
        self.mpc = KoopmanMPC(self.koopman, horizon=8, n_rollouts=16, key=keys[10])

        # Layer 7 (<= 5k params)
        self.reflex = ReflexLoop(self.gatekeeper, self.lqr, dt_reflex=0.01)
        self.store = EpisodicStore(
            capacity=50, state_dim=spec.pos_dim + spec.vel_dim, act_dim=spec.act_dim
        )
        self.planning = PlanningLoop(self.mpc, self.store, dt_plan=1.0)

        # Layer 8 (0 learned params)
        self.cmd_parser = CommandParser()
        self.tel_parser = TelemetryParser()

    def count_parameters(self) -> int:
        """Count total trainable parameters across Layers 1-8 (excluding data stores)."""
        leaves = jax.tree_util.tree_leaves(eqx.filter(self, eqx.is_array))
        store_leaves = jax.tree_util.tree_leaves(eqx.filter(self.store, eqx.is_array))
        store_sizes = sum(x.size for x in store_leaves)
        total = sum(x.size for x in leaves) - store_sizes
        return int(total)


@eqx.filter_jit
def system_tick(
    twin: WorldTwin,
    state: WorldState,
    raw_event: str | None,
    noisy_sensor: Float[Array, "obs_dim"],
    *,
    dt: float = 0.01,
    key: PRNGKeyArray,
) -> tuple[WorldState, Float[Array, "act_dim"], Float[Array, "1"], dict[str, Any]]:
    """Execute one complete runtime tick of the World Model across Layers 1-8.

    Pipeline:
      1. L8: parse raw_event -> update boundary_params
      2. L5: encode noisy_sensor -> latent_obs
      3. L4: integrate state one step (dt based on mode)
      4. L5: EKF update with predicted state + latent_obs -> (mean, cov, surprise)
      5. L2: refresh geometry_latent if needed
      6. L3: update material_props IF material_event flag in aux
      7. L7: ReflexLoop (100 Hz flag) or PlanningLoop (1 Hz flag) -> action
      8. L6: KoopmanMPC refines action
      9. L1: RuntimeGatekeeper -> safe_action
      10. Build next WorldState, return (next_state, safe_action, surprise, diagnostics)
    """
    k1, k2 = jax.random.split(key, 2)

    # 1. Layer 8: parse raw_event -> update boundary_params
    cur_state = state
    if raw_event is not None and len(raw_event.strip()) > 0:
        cur_state = twin.cmd_parser.apply_to_state(raw_event, cur_state)

    # 2. Layer 5: encode noisy_sensor -> latent_obs
    latent_obs = twin.jepa.encode(noisy_sensor)

    # 3. Layer 4: integrate state one step
    pos_dim = cur_state.position.shape[0]
    vel_dim = cur_state.velocity.shape[0]
    combined_state = jnp.concatenate([cur_state.position, cur_state.velocity])
    params_dict = {
        "grav_mu": cur_state.boundary_params[0],
        "drag_coeff": cur_state.boundary_params[1] if cur_state.boundary_params.shape[0] > 1 else 0.0,
    }
    dt_f32 = jnp.asarray(dt, dtype=jnp.float32)
    dx = twin.ude.rhs(cur_state.time[0], combined_state, params_dict)
    predicted_comb = (combined_state + dt_f32 * dx).astype(jnp.float32)

    # 4. Layer 5: EKF update with predicted state + noisy_sensor -> (mean, cov, surprise)
    state_dim = combined_state.shape[0]
    H = jnp.zeros((pos_dim, state_dim), dtype=jnp.float32).at[:pos_dim, :pos_dim].set(
        jnp.eye(pos_dim, dtype=jnp.float32)
    )
    F_jac = jnp.eye(state_dim, dtype=jnp.float32)
    cov_init = jnp.eye(state_dim, dtype=jnp.float32) * 1e-3

    assimilated_comb, _, surprise = twin.ekf.update(
        predicted_comb, cov_init, noisy_sensor, H, obs_valid=True
    )
    new_pos = assimilated_comb[:pos_dim]
    new_vel = assimilated_comb[pos_dim:]

    # 5. Layer 2: refresh geometry_latent if needed
    new_geom_latent = cur_state.geometry_latent

    # 6. Layer 3: update material_props IF material_event flag in aux
    material_event = False
    if isinstance(cur_state.aux, dict):
        material_event = bool(cur_state.aux.get("material_event", False))

    env_feat = jnp.array(
        [cur_state.energy_temp[1] / 1000.0, jnp.linalg.norm(new_vel), 0.1, 0.0],
        dtype=jnp.float32,
    )
    new_mat_props = jax.lax.cond(
        material_event,
        lambda _: twin.degradation(cur_state.material_props, env_feat, dt),
        lambda _: cur_state.material_props,
        operand=None,
    )

    # 7. Layer 7: ReflexLoop (100 Hz flag) or PlanningLoop (1 Hz flag) -> action
    stress_lim = (
        cur_state.boundary_params[2] if cur_state.boundary_params.shape[0] > 2 else 100.0
    )
    def constraints_fn(x, u):
        return {
            "actuator_bound": jnp.max(jnp.abs(u)) - 10.0,
            "stress_bound": jnp.sum(u**2) - stress_lim,
        }

    def cost_fn(x, u):
        return jnp.sum(x[:pos_dim] ** 2) + 0.1 * jnp.sum(u**2)

    z_ref = jnp.zeros(twin.koopman.koopman_dim, dtype=jnp.float32)
    action_reflex, anomaly_flag = twin.reflex(assimilated_comb, z_ref, constraints_fn, surprise)

    # 8. Layer 6: KoopmanMPC refines action
    action_mpc = twin.mpc(assimilated_comb, surprise, cost_fn, constraints_fn, key=k1)
    proposed_action = 0.5 * (action_reflex + action_mpc)

    # 9. Layer 1: RuntimeGatekeeper -> safe_action
    safe_action, modified, c_vals = twin.gatekeeper(assimilated_comb, proposed_action, constraints_fn)

    # In shadow mode (mode == 0), no actuation is commanded
    applied_action = jax.lax.cond(
        cur_state.mode == 0,
        lambda _: jnp.zeros_like(safe_action),
        lambda _: safe_action,
        operand=None,
    )

    # 10. Build next WorldState
    kin_energy = 0.5 * jnp.sum(new_vel**2)
    new_energy_temp = jnp.array([kin_energy, cur_state.energy_temp[1]], dtype=jnp.float32)

    next_state = WorldState(
        position=new_pos,
        velocity=new_vel,
        energy_temp=new_energy_temp,
        geometry_latent=new_geom_latent,
        material_props=new_mat_props,
        boundary_params=cur_state.boundary_params,
        control_action=applied_action,
        surprise_metric=surprise,
        aux=cur_state.aux,
        time=(cur_state.time + dt_f32).astype(jnp.float32),
        mode=cur_state.mode,
    )

    diagnostics = {
        "gatekeeper_modified": modified,
        "anomaly_flag": anomaly_flag,
        "constraint_values": c_vals,
        "surprise": surprise[0],
        "time": next_state.time[0],
    }

    return next_state, applied_action, surprise, diagnostics


def shadow_mode(
    twin: WorldTwin,
    state0: WorldState,
    telemetry_stream: Sequence[tuple[float, str]],
    *,
    key: PRNGKeyArray,
) -> list[tuple[WorldState, dict[str, Any]]]:
    """Iterate telemetry_stream, call system_tick with mode=0, no actuation."""
    history: list[tuple[WorldState, dict[str, Any]]] = []
    current_state = eqx.tree_at(lambda s: s.mode, state0, 0)

    k = key
    for ts, raw_line in telemetry_stream:
        k, subk = jax.random.split(k)
        parsed = twin.tel_parser.parse_line(raw_line)
        pos_dim = current_state.position.shape[0]
        sensor = jnp.array(
            [parsed.get(f"pos_{i}", float(current_state.position[i])) for i in range(pos_dim)],
            dtype=jnp.float32,
        )

        current_state, _, _, diag = system_tick(
            twin, current_state, raw_event=None, noisy_sensor=sensor, dt=0.01, key=subk
        )
        history.append((current_state, diag))

    return history


def counterfactual_rollout(
    twin: WorldTwin,
    state0: WorldState,
    actions: Float[Array, "T act_dim"],
    *,
    dt: float = 0.01,
    key: PRNGKeyArray,
) -> Float[Array, "T state_dim"]:
    """vmap / scan system_tick over T timesteps with given actions."""
    pos_dim = state0.position.shape[0]
    dt_f32 = jnp.asarray(dt, dtype=jnp.float32)

    def step_fn(curr_state, u):
        combined = jnp.concatenate([curr_state.position, curr_state.velocity])
        params_dict = {
            "grav_mu": curr_state.boundary_params[0],
            "drag_coeff": curr_state.boundary_params[1] if curr_state.boundary_params.shape[0] > 1 else 0.0,
        }
        dx = twin.ude.rhs(curr_state.time[0], combined, params_dict)
        dx = dx.at[pos_dim:].add(u[:pos_dim])
        next_comb = (combined + dt_f32 * dx).astype(jnp.float32)
        u_f32 = jnp.asarray(u, dtype=jnp.float32)

        next_st = eqx.tree_at(lambda s: s.position, curr_state, next_comb[:pos_dim])
        next_st = eqx.tree_at(lambda s: s.velocity, next_st, next_comb[pos_dim:])
        next_st = eqx.tree_at(lambda s: s.control_action, next_st, u_f32)
        next_st = eqx.tree_at(lambda s: s.time, next_st, (curr_state.time + dt_f32).astype(jnp.float32))
        return next_st, next_comb

    _, traj = jax.lax.scan(step_fn, state0, actions)
    return traj


def fault_inject(
    twin: WorldTwin,
    state: WorldState,
    fault_spec: dict[str, Any],
) -> WorldState:
    """Use eqx.tree_at to override WorldState fields per fault_spec."""
    updated = state
    for field, val in fault_spec.items():
        arr = jnp.asarray(val, dtype=jnp.float32)
        if field == "material_props":
            updated = eqx.tree_at(lambda s: s.material_props, updated, arr)
        elif field == "boundary_params":
            updated = eqx.tree_at(lambda s: s.boundary_params, updated, arr)
        elif field == "velocity":
            updated = eqx.tree_at(lambda s: s.velocity, updated, arr)
        elif field == "position":
            updated = eqx.tree_at(lambda s: s.position, updated, arr)
        elif field == "energy_temp":
            updated = eqx.tree_at(lambda s: s.energy_temp, updated, arr)
        elif field == "surprise_metric":
            updated = eqx.tree_at(lambda s: s.surprise_metric, updated, arr)
    return updated
