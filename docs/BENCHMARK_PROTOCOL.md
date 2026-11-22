# UWM v3 Pre-Registered Benchmark Protocol & Numeric Thresholds

> Date: 2026-11-22 | Status: PRE-REGISTERED (LOCKED)
> Author: UWM SciML Principal Engineering Team

These pass/fail thresholds are pre-registered prior to running model comparisons on holdout splits.

---

## 1. Acceptance Gates & Targets

| Metric | Target Specification | Gate |
|---|---|---|
| **Analytic Fourier Conduction** | L2 Relative Error < **1.5%** ($< 0.015$) | Gate 1 & 2 |
| **Autodiff Precision (Float64)** | Rel Grad Error < **1e-5**, Rel Laplacian < **1e-4** | Gate 1 |
| **In-Distribution (ID) MAE** | $< 0.75 \, ^\circ\text{C}$ on datacenter thermal field | Gate 3 |
| **Out-Of-Distribution (OOD) MAE** | $< 1.50 \, ^\circ\text{C}$ under $Q_{\text{IT}} \in [30, 40]\, \text{kW}$ load | Gate 3 |
| **Peak Hotspot Error (95th%)** | $< 1.20 \, ^\circ\text{C}$ | Gate 3 |
| **Conformal 90% Coverage** | Between **85.0%** and **95.0%** empirical coverage | Gate 3 |
| **Beverage PU Conservation** | Continuous non-negative accumulation, zero mass loss | Gate 2 |
| **Fouling Monotonicity** | $dR_f/dt \ge 0$ between cleanings | Gate 2 |
| **Tick Inference Latency** | p95 $< 10\, \text{ms}$ on CPU single thread | Target |
| **Zero Data Leakage** | Programmatic assertion on train/test regime disjointness | Mandatory |

---

## 2. Models Benchmarked on Identical Splits
1. **PINN (JAX / Equinox):** Fourier Feature + Physics PDE residual loss + L-BFGS.
2. **LightGBM:** Gradient-boosted decision tree baseline.
3. **Linear Regression:** Standard least-squares polynomial.
4. **FDM Numerical Oracle:** Crank-Nicolson / High-order finite difference solver.
