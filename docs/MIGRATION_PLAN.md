# UWM v3 Migration Plan & Architectural Alignment

> Target: Thermal PINN Integration (Modules A & B)
> Date: 2026-11-22 | Status: IN PROGRESS (Session T0/T1)

---

## 1. Existing Foundation Audit
- Stack: Python 3.12.10, JAX 0.4.35, Equinox 0.11.10, Diffrax 0.6.1, Optax 0.2.4 (with `optax.lbfgs`).
- Added packages: `lightgbm` (4.7.0), `mlflow` (3.18.0), `hydra-core` (1.3.8), `meshio` (5.3.5), `pyvista` (0.49.2), `scipy` (1.18.1), `pint` (0.24.4).
- Test baseline: 69/69 passing tests in existing suite. Additive changes only.

---

## 2. Directory & Module Mapping

```
src/uwm/
  pinn/
    networks.py        # Fourier feature embeddings, modified MLP-ResNet, ensemble wrappers
    autodiff.py        # Forward/reverse mode spatial-temporal differential operators
    nondim.py          # Dimensionless scaling and round-trip transformation
    losses.py          # Composite loss: PDE residual, BC, IC, data, causal/adaptive weights
    trainer.py         # Hybrid optimizer: Optax Adam -> Optax L-BFGS, JIT compiled
    collocation.py     # Sobol, Latin Hypercube, and residual-adaptive point sampling
    uq.py              # Deep ensembles, conformal prediction intervals
  data/
    fetch.py           # Resumable downloads, checksums, offline caching
    loaders.py         # OpenFOAM/VTK field loaders, LBNL telemetry CSV parser
    splits.py          # Disjoint regime holdouts, leakage assertion testing
  baselines/
    numerical_fdm.py   # High-accuracy SciPy/Crank-Nicolson reference solvers
    datadriven_ml.py   # Pure JAX MLP and LightGBM models on matching splits
    neural_operator.py # Spectral Fourier Neural Operator (FNO-2D/3D)
  evaluation/
    metrics.py         # L2 relative, MAE, RMSE, peak hotspot error, conformal coverage
    benchmark.py       # Comparative evaluation harness across all models
    report.py          # High-DPI parity plots, hotspot heatmaps, fault detection lead time
  tracking.py          # MLflow experiment tracking bridge
  packs/
    datacenter_thermal/# Module A DomainPack implementation
    beverage_thermal/  # Module B DomainPack implementation
```

---

## 3. Work Phases (T0 to T4)
- **T0 (Audit & Plan):** Baseline verification, library audits, migration plan.
- **T1 (PINN Foundation):** JAX PINN core, autodiff tests, dimensionless round-trip tests, analytic Fourier & Bessel physics tests.
- **T2 (Module A: Datacenter):** 3D CFD PINN surrogate, telemetry virtual sensor, drift detection, LBNL chiller evaluation.
- **T3 (Module B: Beverage):** 2D Axisymmetric conduction, Pasteurization Units (PU), counter-current heat exchanger fouling estimator ($U(t)$, $R_f(t)$).
- **T4 (Integration & UI):** Extension of `ask` (diagnose, design, what-if, decision), CLI commands, API routes, visual reports.
