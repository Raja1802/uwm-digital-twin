"""Integration test for Oracle Verification Gap reporting.

Implements Acceptance Target #12 and PLAN.md §4.1:
- Target 12: GranularOracle vs surrogate gap metric is computed and written to metrics.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import pytest

from uwm.engine.design_loop import DesignLoop, DesignLoopConfig, run_design_loop
from uwm.engine.world_twin import WorldTwin
from uwm.layers.generative_design import DesignDiffusion
from uwm.packs.asteroid_sampler import AsteroidPack


def test_oracle_gap_reported(temp_run_dir, prng_key):
    """Target 12: Oracle verification runs on top designs and writes gap to metrics.json."""
    k_twin, k_diff, k_loop = jax.random.split(prng_key, 3)

    pack = AsteroidPack()
    twin = WorldTwin(pack, key=k_twin)
    diffusion = DesignDiffusion(
        design_dim=pack.design_space.dim,
        cond_dim=4,
        hidden_dim=32,
        n_res_blocks=2,
        key=k_diff,
    )
    loop = DesignLoop(twin=twin, diffusion=diffusion, pack=pack)

    config = DesignLoopConfig(
        n_candidates_per_round=4,
        n_rounds=1,
        n_scenarios=5,
        top_k_oracle=2,
    )

    spec = {
        "domain_pack": "asteroid_sampler",
        "requirements": {"aperture": 0.30, "gas_pressure": 45.0},
    }

    result = run_design_loop(
        loop,
        spec=spec,
        config=config,
        run_dir=temp_run_dir,
        key=k_loop,
    )

    # 1. Result dictionary has surrogate_vs_oracle_gap
    assert "surrogate_vs_oracle_gap" in result
    gap = result["surrogate_vs_oracle_gap"]
    assert isinstance(gap, float)
    assert 0.0 <= gap <= 10.0

    # 2. metrics.json exists in run_dir and contains the gap
    metrics_file = temp_run_dir / "metrics.json"
    assert metrics_file.exists(), f"metrics.json missing at {metrics_file}"

    with open(metrics_file, "r", encoding="utf-8") as f:
        metrics_data = json.load(f)

    assert "surrogate_vs_oracle_gap" in metrics_data
    assert "oracle_verified" in metrics_data
    assert float(metrics_data["surrogate_vs_oracle_gap"]) == pytest.approx(gap, rel=1e-5)
