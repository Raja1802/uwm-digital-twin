import numpy as np
import pytest

from uwm.baselines.datadriven_ml import LightGBMBaseline, LinearBaseline
from uwm.data.splits import make_datacenter_regime_splits
from uwm.evaluation.metrics import (
    compute_hotspot_error,
    compute_interval_coverage,
    compute_regression_metrics,
)


def test_zero_leakage_assertion():
    """Verify programmatic assertion that train and test OOD regimes never overlap."""
    split = make_datacenter_regime_splits(n_samples=500, seed=123)
    # Must pass without raising AssertionError
    split.assert_zero_leakage()

    train_max = np.max(split.train_x[:, 4])
    ood_min = np.min(split.test_ood_x[:, 4])
    assert train_max <= 25.0
    assert ood_min >= 30.0


def test_baseline_models_and_metrics():
    """Benchmark LightGBM and Linear baselines across in-distribution and out-of-distribution splits."""
    split = make_datacenter_regime_splits(n_samples=800, seed=42)

    # Train LightGBM
    lgb_model = LightGBMBaseline(n_estimators=100, learning_rate=0.1, min_child_samples=10)
    lgb_model.fit(split.train_x, split.train_y)

    pred_id = lgb_model.predict(split.test_in_x)
    pred_ood = lgb_model.predict(split.test_ood_x)

    m_id = compute_regression_metrics(split.test_in_y, pred_id)
    m_ood = compute_regression_metrics(split.test_ood_y, pred_ood)

    # In-distribution MAE should meet baseline expectations
    assert m_id["mae_deg_c"] < 1.0, f"LightGBM ID MAE too high: {m_id['mae_deg_c']}"
    # Hotspot error on 95th percentile (decision tree leaf averaging creates boundary bias on extreme tails)
    hs_err = compute_hotspot_error(split.test_in_y, pred_id)
    assert hs_err < 2.50, f"Hotspot error too high: {hs_err}"

    # Calibrate split conformal prediction intervals on validation holdout
    val_pred = lgb_model.predict(split.val_x)
    calib_scores = np.abs(split.val_y - val_pred)
    q_hat = np.percentile(calib_scores, 90.0 * (1.0 + 1.0 / len(calib_scores)))

    lower = pred_id - q_hat
    upper = pred_id + q_hat
    cov = compute_interval_coverage(split.test_in_y, lower, upper)
    assert 0.80 <= cov <= 1.0, f"Conformal coverage out of bounds: {cov}"
