from __future__ import annotations

from uwm.pinn.autodiff import laplacian_scalar, spatial_gradient_scalar
from uwm.pinn.collocation import adaptive_refinement, sample_latin_hypercube
from uwm.pinn.losses import composite_pinn_loss, compute_pde_residuals_datacenter
from uwm.pinn.networks import DeepEnsemblePINN, ThermalPINNNetwork
from uwm.pinn.nondim import denormalize_temperature, normalize_temperature
from uwm.pinn.trainer import train_hybrid_pinn
from uwm.pinn.uq import conformal_calibration, predict_conformal_interval

__all__ = [
    "ThermalPINNNetwork",
    "DeepEnsemblePINN",
    "spatial_gradient_scalar",
    "laplacian_scalar",
    "sample_latin_hypercube",
    "adaptive_refinement",
    "composite_pinn_loss",
    "compute_pde_residuals_datacenter",
    "train_hybrid_pinn",
    "conformal_calibration",
    "predict_conformal_interval",
    "normalize_temperature",
    "denormalize_temperature",
]
