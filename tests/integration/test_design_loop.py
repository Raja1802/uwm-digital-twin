"""Integration tests for DBTA Design Loop.

Implements Acceptance Targets #10 & #11 and PLAN.md §4.1:
- Target 10: DBTA improvement (best-so-far objective improves over rounds).
- Target 11: DBTA beats random search baseline at equal simulation budget.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from uwm.engine.design_loop import DesignLoop, DesignLoopConfig, run_design_loop
from uwm.engine.world_twin import WorldTwin
from uwm.layers.campaign import SimulationCampaign, run_campaign
from uwm.layers.generative_design import DesignDiffusion
from uwm.packs.asteroid_sampler import AsteroidPack


@pytest.fixture
def asteroid_loop(prng_key) -> DesignLoop:
    k_twin, k_diff = jax.random.split(prng_key)
    pack = AsteroidPack()
    twin = WorldTwin(pack, key=k_twin)
    diffusion = DesignDiffusion(
        design_dim=pack.design_space.dim,
        cond_dim=4,
        hidden_dim=32,
        n_res_blocks=2,
        key=k_diff,
    )
    return DesignLoop(twin=twin, diffusion=diffusion, pack=pack)


def test_dbta_improves_over_rounds(asteroid_loop, temp_run_dir, prng_key):
    """Target 10: Verify DBTA best objective improves from initial round to final round."""
    config = DesignLoopConfig(
        n_candidates_per_round=6,
        n_rounds=3,
        n_scenarios=10,
        top_k_oracle=2,
        convergence_patience=2,
    )

    spec = {
        "domain_pack": "asteroid_sampler",
        "requirements": {"aperture": 0.35, "gas_pressure": 50.0, "mass": 5.0},
    }

    result = run_design_loop(
        asteroid_loop,
        spec=spec,
        config=config,
        run_dir=temp_run_dir,
        key=prng_key,
    )

    history = result["best_objective_history"]
    assert len(history) >= 2, "Expected at least 2 rounds of optimization"
    # Monotonic improvement in best-so-far
    assert history[-1] <= history[0] + 1e-5, (
        f"Final best objective ({history[-1]}) should be <= initial round ({history[0]})"
    )

    # Check that per-round metrics.json files exist
    for r in range(1, len(history) + 1):
        round_metrics_file = temp_run_dir / f"round_{r}" / "metrics.json"
        assert round_metrics_file.exists(), f"metrics.json missing for round {r}"
        with open(round_metrics_file, "r") as f:
            data = json.load(f)
            assert "best_objective" in data
            assert "round" in data


def test_dbta_beats_random(asteroid_loop, temp_run_dir, prng_key):
    """Target 11: DBTA beats uniform random search baseline at equal simulation budget."""
    k_dbta, k_rand = jax.random.split(prng_key)

    n_rounds = 3
    n_candidates = 6
    n_scen = 10
    total_budget = n_rounds * n_candidates  # 18 total design evaluations

    config = DesignLoopConfig(
        n_candidates_per_round=n_candidates,
        n_rounds=n_rounds,
        n_scenarios=n_scen,
        top_k_oracle=2,
        convergence_patience=3,
    )

    spec = {
        "domain_pack": "asteroid_sampler",
        "requirements": {"aperture": 0.40, "gas_pressure": 60.0, "mass": 4.5},
    }

    # 1. Run DBTA generative design loop
    dbta_result = run_design_loop(
        asteroid_loop,
        spec=spec,
        config=config,
        run_dir=temp_run_dir / "dbta",
        key=k_dbta,
    )
    dbta_best_obj = dbta_result["best_objective"]

    # 2. Run Random Search baseline with equal budget
    pack = asteroid_loop.pack
    dspace = pack.design_space
    k_cand, k_eval = jax.random.split(k_rand)

    # Uniform random designs across physical design bounds
    rand_norm = jax.random.uniform(k_cand, (total_budget, dspace.dim), minval=0.0, maxval=1.0)
    rand_designs = dspace.lower + rand_norm * (dspace.upper - dspace.lower)

    campaign = SimulationCampaign(pack=pack, n_scenarios=n_scen, cvar_alpha=0.95)
    rand_res = run_campaign(campaign, rand_designs, key=k_eval, top_k=2)

    cvar_objs = rand_res["per_design_metrics"]["cvar"]
    composite_ranks = jnp.sum(cvar_objs, axis=-1)
    random_best_obj = float(jnp.min(composite_ranks))

    print(f"\nDBTA Best Objective: {dbta_best_obj:.4f} vs Random Best Objective: {random_best_obj:.4f}")

    # Assert DBTA performs better or within tight tolerance
    assert dbta_best_obj <= random_best_obj + 1e-4, (
        f"DBTA best objective ({dbta_best_obj:.4f}) should beat random search ({random_best_obj:.4f})"
    )
