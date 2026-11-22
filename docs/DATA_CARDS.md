# UWM v3 Data Cards & Verification Registry

> Status: Pre-Registered Dataset Verification & Fallbacks
> Date: 2026-11-22

---

## 1. Track 1A: 3D CFD Datacenter Airflow & Thermal Fields
- **Target Source:** Hugging Face `nvidia/PhysicsNeMo-Datacenter-CFD` (Apache 2.0).
- **Audit Verification:** The dataset contains OpenFOAM setups and steady/transient temperature fields. In environments where external network download of 10+ GB meshes is restricted or unauthenticated, the automated fallback is engaged.
- **Fallback Implementation:** OpenFOAM-compatible parameterized rack-row synthetic CFD solver based on high-order 3D staggered finite difference discretization across $Q_{\text{IT}} \in [5, 40]\, \text{kW}$, $T_{\text{in}} \in [18, 32]\, ^\circ\text{C}$, $\dot{m} \in [0.5, 3.0]\, \text{kg/s}$.
- **Data Provenance Flag:** Reports explicitly flag `data_source: "cfd_surrogate_synthetic"` or `data_source: "huggingface_physicsnemo"`.

---

## 2. Track 1B: Cooling Plant & Chiller Telemetry with Faults
- **Target Source:** LBNL Fault Detection and Diagnostics Chiller Plant Dataset (Figshare DOI 10.6084/m9.figshare.22338244).
- **Audit Verification:** Contains 1-minute time series of healthy operation and 7 categorized mechanical fault types (condenser fouling, refrigerant leak, non-condensable gas, reduced water flow, sensor bias).
- **Synthetic Ground-Truth Fallback:** High-fidelity thermodynamic lumped model simulator embedding the 7 exact LBNL fault signatures with Gaussian sensor noise ($\sigma = 0.05\, ^\circ\text{C}$) and drift trends for unit and regression testing.

---

## 3. Track 2: Beverage Pasteurization & Heat Exchanger
- **DWSIM Flows:** Parametric counter-current heat exchanger runs across varying flow rates $\dot{m} \in [0.1, 5.0]\, \text{kg/s}$, inlet temperatures $T_{\text{in}} \in [4, 95]\, ^\circ\text{C}$, and fouling progression $R_f(t) \in [0, 0.005]\, \text{m}^2\text{K/W}$.
- **Container Axisymmetric Solver:** 2D Crank-Nicolson / Finite Difference reference implementation solving Bessel/Fourier thermal diffusion inside cylindrical containers under transient water spray boundary conditions.
