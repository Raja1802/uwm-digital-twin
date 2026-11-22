"""Unit tests for Layer 10: Simulation Campaign."""

from __future__ import annotations

from typing import Any
import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from jaxtyping import Array, Float, PRNGKeyArray

from uwm.core.domain import DesignSpaceSpec, DomainPack
from uwm.core.state import StateSpec, WorldState
from uwm.layers.campaign import SimulationCampaign, mine_failures, run_campaign


class MockStateSpec:
    pos_dim = 3
    vel_dim = 3
    geom_dim = 4
    bnd_dim = 4
    act_dim = 2
    aux_tree_def = None

    def make_initial_state(self, key: PRNGKeyArray, config: dict[str, Any] | None = None) -> WorldState:
        return WorldState(
            position=jnp.array([1.0, 0.0, 0.0]),
            velocity=jnp.zeros(3),
            energy_temp=jnp.array([0.0, 300.0]),
            geometry_latent=jnp.zeros(4),
            material_props=jnp.array([1e6, 10.0, 0.0]),
            boundary_params=jnp.array([1.0, 0.1, 5.0, 400.0]),
            control_action=jnp.zeros(2),
            surprise_metric=jnp.zeros(1),
            aux=None,
            time=jnp.zeros(1),
            mode=1,
        )

    def validate_state(self, state: WorldState) -> bool:
        return True


class MockPack:
    state_spec = MockStateSpec()
    name = "mock_pack"
    inactive_layers = {}

    @property
    def design_space(self) -> DesignSpaceSpec:
        return DesignSpaceSpec(
            dim=6,
            lower=jnp.full((6,), -1.0),
            upper=jnp.full((6,), 1.0),
            geom_latent_slice=slice(0, 4),
            mass_budget=10.0,
            min_wall_thickness=0.01,
            description=[f"p_{i}" for i in range(6)],
        )

    def dynamics(self, state: WorldState, action: Float[Array, "act_dim"], params: dict[str, Any], t: float) -> WorldState:
        # Simple damped harmonic oscillator dynamics
        k_val = float(params.get("spring_k", 1.0))
        d_val = float(params.get("damping", 0.1))
        d_pos = state.velocity
        d_vel = -k_val * state.position - d_val * state.velocity
        return eqx.tree_at(lambda s: s.position, state, d_pos)

    def constraints(self, state: WorldState, action: Float[Array, "act_dim"], params: dict[str, Any]) -> dict[str, Float[Array, ""]]:
        limit = float(params.get("pos_limit", 2.0))
        return {
            "pos_limit": jnp.linalg.norm(state.position) - limit,
        }

    def objectives(self, state: WorldState, trajectory: Any, params: dict[str, Any]) -> dict[str, Float[Array, ""]]:
        return {
            "energy_loss": jnp.sum(state.position**2) + jnp.sum(state.velocity**2),
            "control_effort": jnp.sum(state.control_action**2),
        }

    def scenario_sampler(self, key: PRNGKeyArray, n: int) -> list[dict[str, Any]]:
        k1, k2, k3 = jax.random.split(key, 3)
        ks = jax.random.uniform(k1, (n,), minval=0.5, maxval=2.0)
        ds = jax.random.uniform(k2, (n,), minval=0.05, maxval=0.5)
        limits = jax.random.uniform(k3, (n,), minval=1.2, maxval=2.5)
        return [
            {"spring_k": float(ks[i]), "damping": float(ds[i]), "pos_limit": float(limits[i])}
            for i in range(n)
        ]

    def oracle(self, design_vec: Float[Array, "design_dim"], scenario: dict[str, Any], key: PRNGKeyArray) -> dict[str, Any]:
        return {
            "energy_loss": 0.5 * float(jnp.sum(design_vec**2)),
            "control_effort": 0.1,
        }

    @property
    def renderers(self) -> dict[str, Any]:
        return {}


def test_simulation_campaign_metrics_and_pareto(prng_key):
    pack = MockPack()
    campaign = SimulationCampaign(pack=pack, n_scenarios=20, cvar_alpha=0.90)

    N = 4
    k1, k2 = jax.random.split(prng_key)
    designs = jax.random.uniform(k1, (N, 6), minval=-1.0, maxval=1.0)

    results = run_campaign(campaign, designs, key=k2, top_k=2)

    # 1. Check required keys in metrics
    metrics = results["per_design_metrics"]
    for key in ["mean", "q05", "q50", "q95", "cvar", "p_req", "violations"]:
        assert key in metrics, f"Missing metric key: {key}"
        assert metrics[key].shape[0] == N, f"Mismatch in N dimension for {key}"

    # 2. Check CVaR >= mean objective
    cvar = metrics["cvar"]
    mean = metrics["mean"]
    assert jnp.all(cvar >= mean - 1e-5), f"CVaR should be >= mean objective, got diff {cvar - mean}"

    # 3. Check Pareto front
    pareto_front = results["pareto_front"]
    pareto_indices = results["pareto_indices"]
    assert len(pareto_indices) > 0
    assert pareto_front.shape[0] == len(pareto_indices)

    # Non-dominated test: no design on pareto front dominates another
    for i in range(len(pareto_front)):
        for j in range(len(pareto_front)):
            if i != j:
                p_i = pareto_front[i]
                p_j = pareto_front[j]
                dominates = jnp.all(p_i <= p_j + 1e-6) and jnp.any(p_i < p_j - 1e-6)
                assert not dominates, f"Pareto point {i} strictly dominates {j} on Pareto front"

    # 4. Check sensitivity and oracle results
    assert "sensitivity" in results
    assert "oracle_results" in results
    assert results["surrogate_vs_oracle_gap"] >= 0.0


def test_mine_failures():
    dummy_failures = [
        {"spring_k": 2.5, "damping": 0.01, "pos_limit": 0.5, "failed_design_idx": 0},
        {"spring_k": 2.6, "damping": 0.02, "pos_limit": 0.4, "failed_design_idx": 1},
        {"spring_k": 0.2, "damping": 0.9, "pos_limit": 0.6, "failed_design_idx": 2},
    ]

    clusters_info = mine_failures(dummy_failures, n_clusters=2)
    assert clusters_info["cluster_count"] > 0
    assert "clusters" in clusters_info
    assert clusters_info["total_failures"] == 3
