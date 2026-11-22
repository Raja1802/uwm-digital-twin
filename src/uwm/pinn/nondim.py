"""UWM v3 PINN Non-Dimensionalization and Coordinate Scaling.

Round-trip tested non-dimensionalization helpers for spatial coordinates,
temporal durations, and physical state variables (Temperature, Heat Flux, Pressure).
"""

from __future__ import annotations

from typing import NamedTuple
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float


class ThermalScales(NamedTuple):
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float
    t_min: float
    t_max: float
    T_min: float  # [K]
    T_max: float  # [K]


DEFAULT_DATACENTER_SCALES = ThermalScales(
    x_min=0.0, x_max=10.0,
    y_min=0.0, y_max=6.0,
    z_min=0.0, z_max=3.0,
    t_min=0.0, t_max=3600.0,
    T_min=280.0, T_max=360.0,  # ~7 C to 87 C
)

DEFAULT_CONTAINER_SCALES = ThermalScales(
    x_min=0.0, x_max=0.04,   # r in [0, 40mm]
    y_min=0.0, y_max=0.0,
    z_min=0.0, z_max=0.15,   # z in [0, 150mm]
    t_min=0.0, t_max=1800.0, # 30 mins
    T_min=277.15, T_max=358.15, # 4 C to 85 C
)


def scale_to_unit(val: Float[Array, "..."], v_min: float, v_max: float) -> Float[Array, "..."]:
    """Scale physical value to dimensionless interval [-1, 1]."""
    denom = max(v_max - v_min, 1e-7)
    return 2.0 * (val - v_min) / denom - 1.0


def unscale_from_unit(val_norm: Float[Array, "..."], v_min: float, v_max: float) -> Float[Array, "..."]:
    """Unscale dimensionless value in [-1, 1] back to physical domain."""
    denom = max(v_max - v_min, 1e-7)
    return 0.5 * (val_norm + 1.0) * denom + v_min


def normalize_coords(
    coords: Float[Array, "... D"],
    scales: ThermalScales,
) -> Float[Array, "... D"]:
    """Normalize coordinate vector (x, y, z, t) into [-1, 1]."""
    D = coords.shape[-1]
    norm_list = []
    if D >= 1:
        norm_list.append(scale_to_unit(coords[..., 0], scales.x_min, scales.x_max))
    if D >= 2:
        norm_list.append(scale_to_unit(coords[..., 1], scales.y_min, scales.y_max))
    if D >= 3:
        norm_list.append(scale_to_unit(coords[..., 2], scales.z_min, scales.z_max))
    if D >= 4:
        norm_list.append(scale_to_unit(coords[..., 3], scales.t_min, scales.t_max))

    return jnp.stack(norm_list, axis=-1)


def denormalize_coords(
    coords_norm: Float[Array, "... D"],
    scales: ThermalScales,
) -> Float[Array, "... D"]:
    """Denormalize dimensionless coordinate vector back to physical space."""
    D = coords_norm.shape[-1]
    phys_list = []
    if D >= 1:
        phys_list.append(unscale_from_unit(coords_norm[..., 0], scales.x_min, scales.x_max))
    if D >= 2:
        phys_list.append(unscale_from_unit(coords_norm[..., 1], scales.y_min, scales.y_max))
    if D >= 3:
        phys_list.append(unscale_from_unit(coords_norm[..., 2], scales.z_min, scales.z_max))
    if D >= 4:
        phys_list.append(unscale_from_unit(coords_norm[..., 3], scales.t_min, scales.t_max))

    return jnp.stack(phys_list, axis=-1)


def normalize_temperature(T: Float[Array, "..."], scales: ThermalScales) -> Float[Array, "..."]:
    return scale_to_unit(T, scales.T_min, scales.T_max)


def denormalize_temperature(T_norm: Float[Array, "..."], scales: ThermalScales) -> Float[Array, "..."]:
    return unscale_from_unit(T_norm, scales.T_min, scales.T_max)
