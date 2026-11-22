"""UWM v3 Epistemic Uncertainty Quantification & Conformal Calibration.

Implements deep ensemble uncertainty estimates and split-conformal prediction intervals.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from uwm.pinn.networks import DeepEnsemblePINN


def conformal_calibration(
    ensemble: DeepEnsemblePINN,
    val_inputs: Float[Array, "N_val in_dim"],
    val_targets: Float[Array, "N_val 1"],
    alpha: float = 0.10,  # 90% confidence target
) -> float:
    """Compute empirical conformal quantile q_hat on calibration holdout."""
    means, stds = jax.vmap(ensemble.predict_mean_std)(val_inputs)
    # Non-conformity score: standardized residual
    scores = jnp.abs(val_targets - means) / jnp.maximum(stds, 1e-4)
    scores_flat = jnp.squeeze(scores)

    N = scores_flat.shape[0]
    p = (1.0 - alpha) * (1.0 + 1.0 / N)
    p_clamped = min(max(p, 0.0), 1.0)
    q_hat = float(jnp.percentile(scores_flat, p_clamped * 100.0))
    return q_hat


def predict_conformal_interval(
    ensemble: DeepEnsemblePINN,
    x: Float[Array, "in_dim"],
    q_hat: float,
) -> tuple[Float[Array, "1"], Float[Array, "1"], Float[Array, "1"]]:
    """Compute calibrated (lower_bound, mean, upper_bound) prediction interval."""
    mean, std = ensemble.predict_mean_std(x)
    margin = q_hat * std
    return mean - margin, mean, mean + margin
