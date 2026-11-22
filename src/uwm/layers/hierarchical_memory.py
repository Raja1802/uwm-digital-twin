"""Layer 7: Hierarchical Time and Memory.

Implements PLAN.md §2.11.
- ReflexLoop: Fast 100 Hz stabilization and anomaly reaction loop.
- PlanningLoop: Slow 1 Hz lookahead planning loop with episodic memory retrieval.
- EpisodicStore: Fixed-size circular buffer of (state, shock, action, outcome) tuples.
"""

from __future__ import annotations

from typing import Any, Callable
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from uwm.layers.koopman_control import KoopmanLQR, KoopmanMPC
from uwm.layers.math_invariants import RuntimeGatekeeper


class EpisodicStore(eqx.Module):
    """Fixed-size circular causal store of (state, shock, action, outcome) tuples.

    Storage arrays (capacity x dim) are DATA, not parameters.
    """

    states: Float[Array, "capacity state_dim"]
    shocks: Float[Array, "capacity 1"]
    actions: Float[Array, "capacity act_dim"]
    outcomes: Float[Array, "capacity 1"]
    write_ptr: int = eqx.field(static=False)
    capacity: int = eqx.field(static=True)
    state_dim: int = eqx.field(static=True)
    act_dim: int = eqx.field(static=True)

    def __init__(self, capacity: int = 50, state_dim: int = 6, act_dim: int = 3) -> None:
        self.capacity = capacity
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.states = jnp.zeros((capacity, state_dim), dtype=jnp.float32)
        self.shocks = jnp.zeros((capacity, 1), dtype=jnp.float32)
        self.actions = jnp.zeros((capacity, act_dim), dtype=jnp.float32)
        self.outcomes = jnp.zeros((capacity, 1), dtype=jnp.float32)
        self.write_ptr = 0

    def write(
        self,
        state: Float[Array, "state_dim"],
        shock: Float[Array, "1"] | float,
        action: Float[Array, "act_dim"],
        outcome: Float[Array, "1"] | float,
    ) -> EpisodicStore:
        """Pure update: inserts tuple into circular buffer at write_ptr % capacity."""
        idx = self.write_ptr % self.capacity
        shock_arr = jnp.reshape(jnp.asarray(shock, dtype=jnp.float32), (1,))
        outcome_arr = jnp.reshape(jnp.asarray(outcome, dtype=jnp.float32), (1,))

        new_states = self.states.at[idx].set(jnp.asarray(state, dtype=jnp.float32))
        new_shocks = self.shocks.at[idx].set(shock_arr)
        new_actions = self.actions.at[idx].set(jnp.asarray(action, dtype=jnp.float32))
        new_outcomes = self.outcomes.at[idx].set(outcome_arr)

        updated = eqx.tree_at(lambda s: s.states, self, new_states)
        updated = eqx.tree_at(lambda s: s.shocks, updated, new_shocks)
        updated = eqx.tree_at(lambda s: s.actions, updated, new_actions)
        updated = eqx.tree_at(lambda s: s.outcomes, updated, new_outcomes)
        updated = eqx.tree_at(lambda s: s.write_ptr, updated, self.write_ptr + 1)
        return updated

    def retrieve_top_k(
        self,
        query: Float[Array, "state_dim"],
        k: int = 5,
    ) -> tuple[Float[Array, "k state_dim"], Float[Array, "k"]]:
        """Retrieve top-k most similar past states using cosine similarity."""
        q_norm = jnp.linalg.norm(query) + 1e-8
        s_norms = jnp.linalg.norm(self.states, axis=1) + 1e-8
        similarities = (self.states @ query) / (q_norm * s_norms)

        # Get top-k indices (largest similarity scores)
        k_clamped = min(k, self.capacity)
        top_k_indices = jnp.argsort(similarities)[-k_clamped:][::-1]
        top_states = self.states[top_k_indices]
        top_scores = similarities[top_k_indices]
        return top_states, top_scores


class ReflexLoop(eqx.Module):
    """Fast 100 Hz stabilization and anomaly reaction reflex loop.

    dt_reflex = 0.01 s.
    anomaly_flag = True if surprise > threshold or gatekeeper modified action.
    """

    gatekeeper: RuntimeGatekeeper
    lqr: KoopmanLQR
    dt_reflex: float = eqx.field(static=True)

    def __init__(
        self,
        gatekeeper: RuntimeGatekeeper,
        lqr: KoopmanLQR,
        dt_reflex: float = 0.01,
    ) -> None:
        self.gatekeeper = gatekeeper
        self.lqr = lqr
        self.dt_reflex = dt_reflex

    def __call__(
        self,
        state: Float[Array, "state_dim"],
        z_ref: Float[Array, "koopman_dim"],
        constraints_fn: Callable[[Float[Array, "state_dim"], Float[Array, "act_dim"]], dict[str, Float[Array, ""]]],
        surprise: Float[Array, "1"] | None = None,
        surprise_threshold: float = 5.0,
    ) -> tuple[Float[Array, "act_dim"], Any]:
        """Compute fast feedback action and flag anomalies."""
        proposed_action = self.lqr(state, z_ref)
        safe_action, modified, _ = self.gatekeeper(state, proposed_action, constraints_fn)

        surprise_cond = (surprise[0] > surprise_threshold) if surprise is not None else False
        anomaly_flag = jnp.logical_or(surprise_cond, modified)
        return safe_action, anomaly_flag


class PlanningLoop(eqx.Module):
    """Slow 1 Hz lookahead planning loop with episodic memory retrieval.

    dt_plan = 1.0 s.
    """

    mpc: KoopmanMPC
    store: EpisodicStore
    dt_plan: float = eqx.field(static=True)

    def __init__(
        self,
        mpc: KoopmanMPC,
        store: EpisodicStore,
        dt_plan: float = 1.0,
    ) -> None:
        self.mpc = mpc
        self.store = store
        self.dt_plan = dt_plan

    def __call__(
        self,
        state: Float[Array, "state_dim"],
        surprise: Float[Array, "1"],
        cost_fn: Callable[[Float[Array, "state_dim"], Float[Array, "act_dim"]], Float[Array, ""]],
        constraints_fn: Any = None,
        *,
        key: PRNGKeyArray,
    ) -> tuple[Float[Array, "act_dim"], Float[Array, "horizon state_dim"]]:
        """Generate long-horizon planned action and forecast trajectory."""
        # Seed / query top-k retrieved episodes from EpisodicStore
        retrieved_states, _ = self.store.retrieve_top_k(state, k=3)

        # Plan action via KoopmanMPC
        planned_action = self.mpc(state, surprise, cost_fn, constraints_fn, key=key)

        # Build forecast trajectory in Koopman space
        z0 = self.mpc.koopman.encode(state)
        action_seq = jnp.tile(planned_action, (self.mpc.horizon, 1))
        z_seq = self.mpc.koopman.rollout(z0, action_seq)
        forecast_states = jax.vmap(self.mpc.koopman.decode)(z_seq)

        return planned_action, forecast_states
