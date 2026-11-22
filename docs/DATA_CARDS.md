# UWM v3 Data Cards & Verification Registry

> Status: Pre-Registered Dataset Verification & Fallbacks
> Date: 2026-11-22

---

## 1. Track 1A: 3D CFD Datacenter Airflow & Thermal Fields
- **Target Source:** Hugging Face `nvidia/PhysicsNeMo-Datacenter-CFD` (Apache 2.0).
- **Live Verification Status:** VERIFIED & DOWNLOADED (`data/datacenter/live/internal_811.vtu`).
- **File Size:** 207,199,243 bytes (197.6 MB).
- **Format:** VTK Unstructured Grid XML (VTU), parsed directly with `meshio`.
- **Node Count:** 7,372,800 mesh vertices (6,038,346 valid fluid points).
- **Physical Fields Verified:**
  - Coordinates: $X \in [0.0, 40.0]\,\text{m}$, $Y \in [-3.95, 0.05]\,\text{m}$, $Z \in [0.0, 3.2]\,\text{m}$
  - Velocity $\mathbf{u} = (u_x, u_y, u_z)$: norm $\min=0.88\,\text{m/s}$, $\text{mean}=1.98\,\text{m/s}$, $\max=3.62\,\text{m/s}$
  - Temperature $T$: normalized OpenFOAM scalar field
  - Pressure $p$: continuous spatial pressure field
- **Test Gate:** Verified via `tests/physics/test_live_openfoam_cfd.py` (Holdout MAE: $0.0794$, Relative $L_2$ error: $15.08\%$).

---

## 2. Track 1B: Cooling Plant & Chiller Telemetry with Faults
- **Target Source:** LBNL Fault Detection and Diagnostics Chiller Plant Dataset (Figshare DOI 10.6084/m9.figshare.22338244).
- **Audit Verification:** Contains 1-minute time series of healthy operation and 7 categorized mechanical fault types (condenser fouling, refrigerant leak, non-condensable gas, reduced water flow, sensor bias).
- **Synthetic Ground-Truth Fallback:** High-fidelity thermodynamic lumped model simulator embedding the 7 exact LBNL fault signatures with Gaussian sensor noise ($\sigma = 0.05\, ^\circ\text{C}$) and drift trends for unit and regression testing.

---

## 3. Track 2: Beverage Pasteurization & Heat Exchanger
- **DWSIM Flows:** Parametric counter-current heat exchanger runs across varying flow rates $\dot{m} \in [0.1, 5.0]\, \text{kg/s}$, inlet temperatures $T_{\text{in}} \in [4, 95]\, ^\circ\text{C}$, and fouling progression $R_f(t) \in [0, 0.005]\, \text{m}^2\text{K/W}$.
- **Container Axisymmetric Solver:** 2D Crank-Nicolson / Finite Difference reference implementation solving Bessel/Fourier thermal diffusion inside cylindrical containers under transient water spray boundary conditions.
