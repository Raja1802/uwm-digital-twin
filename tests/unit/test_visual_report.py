"""Unit tests for Layer 11: Visual Reporting."""

from __future__ import annotations

import datetime
from pathlib import Path
import jax.numpy as jnp
import pytest

from uwm.core.manifest import RunManifest
from uwm.layers.visual_report import generate_report


def test_generate_report(temp_run_dir):
    manifest = RunManifest(
        run_id="test_run_001",
        git_hash="abcdef0",
        created_at=datetime.datetime.now(datetime.timezone.utc),
        jax_seed=42,
        numpy_seed=42,
        config_hash="deadbeef",
        device="cpu",
        jax_backend="cpu",
        lib_versions={"jax": "0.4.35", "equinox": "0.11.10"},
        domain_pack="asteroid_sampler",
        answer_type="design",
        mission_spec_path="specs/mission.yaml",
    )

    N = 6
    campaign_result = {
        "per_design_metrics": {
            "mean": jnp.array([[1.0, 5.0], [0.8, 6.0], [1.2, 4.0], [0.9, 5.5], [1.1, 4.8], [0.7, 7.0]]),
            "q05": jnp.array([[0.8, 4.0], [0.6, 5.0], [1.0, 3.0], [0.7, 4.5], [0.9, 4.0], [0.5, 6.0]]),
            "q50": jnp.array([[1.0, 5.0], [0.8, 6.0], [1.2, 4.0], [0.9, 5.5], [1.1, 4.8], [0.7, 7.0]]),
            "q95": jnp.array([[1.3, 6.5], [1.1, 7.2], [1.5, 5.2], [1.2, 6.8], [1.4, 5.9], [1.0, 8.2]]),
            "cvar": jnp.array([[1.2, 6.2], [1.0, 7.0], [1.4, 5.0], [1.1, 6.5], [1.3, 5.6], [0.9, 8.0]]),
            "p_req": jnp.array([[0.95, 0.90], [0.88, 0.92], [0.98, 0.85], [0.91, 0.89], [0.94, 0.91], [0.82, 0.95]]),
            "violations": jnp.array([[0.05, 0.10], [0.12, 0.08], [0.02, 0.15], [0.09, 0.11], [0.06, 0.09], [0.18, 0.05]]),
        },
        "objective_names": ["inv_collected_mass", "hardware_mass"],
        "constraint_names": ["min_wall_thickness", "peak_force"],
        "pareto_indices": jnp.array([1, 2, 5]),
        "sensitivity": {
            "sobol_indices": {"gravity_GM": 0.42, "cohesion_Pa": 0.35, "boulder_density": 0.12, "slope": 0.07},
            "dominant_driver": "gravity_GM",
        },
        "failures": [
            {"GM": 4.1, "cohesion": 480.0, "failed_design_idx": 5, "constraint_violations": {"peak_force": 12.5}}
        ],
        "surrogate_vs_oracle_gap": 0.08,
    }

    top_designs = jnp.zeros((3, 70), dtype=jnp.float32)

    report_path = generate_report(
        run_dir=temp_run_dir,
        pack=None,
        campaign_result=campaign_result,
        top_designs=top_designs,
        oracle_results={"design_1": {"collected_mass_g": 68.5, "peak_force_N": 42.0}},
        manifest=manifest,
        export_png=False,
    )

    assert report_path.exists(), "report.html was not created"
    assert report_path.is_file(), "report.html is not a file"

    size_bytes = report_path.stat().st_size
    assert size_bytes > 10 * 1024, f"Report size ({size_bytes} bytes) must be > 10KB"

    content = report_path.read_text(encoding="utf-8")
    assert "plotly" in content.lower(), "Report HTML must contain Plotly code/references"
    assert "UWM Decision Record" in content
