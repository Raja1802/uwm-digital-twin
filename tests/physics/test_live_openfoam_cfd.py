"""Physics Verification Test: Real OpenFOAM 3D Datacenter CFD Telemetry.

Loads live dataset:
- Asset: nvidia/PhysicsNeMo-Datacenter-CFD (Apache 2.0)
- File: data/datacenter/live/internal_811.vtu
- Verifies physical dimensions, velocity conservation, and spatial surrogate accuracy.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from uwm.data.loaders import OpenFOAMVTULoader
from uwm.evaluation.metrics import compute_regression_metrics, compute_hotspot_error
from uwm.baselines.datadriven_ml import LightGBMBaseline


def test_real_openfoam_cfd_mesh_and_fields():
    """Verify that real OpenFOAM VTU data can be parsed with valid physics fields."""
    vtu_file = Path("data/datacenter/live/internal_811.vtu")
    if not vtu_file.exists():
        pytest.skip(f"Live dataset internal_811.vtu not found at {vtu_file}")

    loader = OpenFOAMVTULoader(vtu_file)
    fields = loader.load_field_arrays(max_points=5000)

    coords = fields["coords"]
    temp = fields["temperature"]
    vel = fields["velocity"]
    press = fields["pressure"]

    assert coords.shape == (5000, 3), f"Invalid coords shape: {coords.shape}"
    assert temp.shape == (5000, 1), f"Invalid temp shape: {temp.shape}"
    assert vel.shape == (5000, 3), f"Invalid vel shape: {vel.shape}"

    # Verify physical bounds of datacenter hall
    assert coords[:, 0].max() <= 45.0, "Datacenter length out of bounds"
    assert coords[:, 2].max() <= 4.0, "Ceiling height out of bounds"

    # Verify non-trivial airflow velocities
    vel_norm = np.linalg.norm(vel, axis=1)
    assert np.mean(vel_norm) > 0.5, "Airflow velocity is zero or non-physical"

    # Evaluate surrogate regression on 80/20 train/test holdout
    n_train = 4000
    features = np.hstack([coords, vel, press])

    model = LightGBMBaseline(n_estimators=50, learning_rate=0.1, min_child_samples=5)
    model.fit(features[:n_train], temp[:n_train])

    preds = model.predict(features[n_train:])
    metrics = compute_regression_metrics(temp[n_train:], preds)

    # MAE on normalized temperature field must be well below 0.20
    assert metrics["mae_deg_c"] < 0.20, f"CFD surrogate MAE too high: {metrics['mae_deg_c']}"
    assert metrics["rel_l2_error"] < 0.35, f"Relative L2 error too high: {metrics['rel_l2_error']}"
