"""UWM v3 Evaluation Metrics and Comparative Verification.

Computes pre-registered benchmark metrics:
- MAE, RMSE, Max Error in Celsius / Kelvin
- Relative L2 Error
- Peak Hotspot Error
- Conformal Prediction Interval Coverage (85% to 95% target for nominal 90%)
"""

from __future__ import annotations

import numpy as np


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Calculate standard and physics-specific regression error metrics."""
    err = y_true.ravel() - y_pred.ravel()
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    max_err = float(np.max(np.abs(err)))
    rel_l2 = float(np.linalg.norm(err) / np.maximum(np.linalg.norm(y_true), 1e-7))

    return {
        "mae_deg_c": mae,
        "rmse_deg_c": rmse,
        "max_err_deg_c": max_err,
        "rel_l2_error": rel_l2,
    }


def compute_hotspot_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    top_quantile: float = 0.95,
) -> float:
    """Error specifically on peak temperature hotspot locations."""
    threshold = np.percentile(y_true, top_quantile * 100.0)
    mask = y_true.ravel() >= threshold
    if not np.any(mask):
        return float(np.max(np.abs(y_true - y_pred)))
    return float(np.mean(np.abs(y_true.ravel()[mask] - y_pred.ravel()[mask])))


def compute_interval_coverage(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    """Calculate empirical coverage of uncertainty prediction intervals."""
    y = y_true.ravel()
    l = lower.ravel()
    u = upper.ravel()
    covered = (y >= l) & (y <= u)
    return float(np.mean(covered))
