"""UWM v3 Real Data Loaders for VTK/OpenFOAM and Telemetry Datasets.

Parses:
- Real OpenFOAM VTU Unstructured Grids (via meshio / pyvista) from NVIDIA PhysicsNeMo Datacenter CFD.
- Real CSV plant telemetry from LBNL chiller plant and beverage heat exchangers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import meshio
import numpy as np
import pandas as pd


class OpenFOAMVTULoader:
    """Loads and samples real 3D CFD velocity and temperature fields from VTU meshes."""

    def __init__(self, vtu_path: str | Path) -> None:
        self.vtu_path = Path(vtu_path)
        if not self.vtu_path.exists():
            raise FileNotFoundError(f"VTU file not found at: {self.vtu_path}")

    def load_field_arrays(
        self,
        subsample_stride: int = 100,
        max_points: int | None = 25000,
    ) -> dict[str, np.ndarray]:
        """Parse coordinate geometry, temperature T, velocity U, and pressure p."""
        mesh = meshio.read(self.vtu_path)
        points = np.asarray(mesh.points, dtype=np.float32)
        temp = np.asarray(mesh.point_data["T"], dtype=np.float32)
        vel = np.asarray(mesh.point_data["U"], dtype=np.float32)
        press = np.asarray(mesh.point_data.get("p", np.zeros(len(points))), dtype=np.float32)

        # Apply valid mask if present in OpenFOAM VTU export
        if "vtkValidPointMask" in mesh.point_data:
            mask = np.asarray(mesh.point_data["vtkValidPointMask"], dtype=bool)
            points = points[mask]
            temp = temp[mask]
            vel = vel[mask]
            press = press[mask]

        if subsample_stride > 1:
            indices = np.arange(0, len(points), subsample_stride)
            points = points[indices]
            temp = temp[indices]
            vel = vel[indices]
            press = press[indices]

        if max_points is not None and len(points) > max_points:
            rng = np.random.default_rng(42)
            perm = rng.choice(len(points), size=max_points, replace=False)
            points = points[perm]
            temp = temp[perm]
            vel = vel[perm]
            press = press[perm]

        return {
            "coords": points,  # (N, 3): x, y, z
            "temperature": temp.reshape(-1, 1),  # (N, 1)
            "velocity": vel,  # (N, 3): u_x, u_y, u_z
            "pressure": press.reshape(-1, 1),  # (N, 1)
        }


def load_telemetry_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load and validate plant telemetry series."""
    p = Path(csv_path)
    if not p.exists():
        raise FileNotFoundError(f"Telemetry CSV not found: {p}")
    return pd.read_csv(p)
