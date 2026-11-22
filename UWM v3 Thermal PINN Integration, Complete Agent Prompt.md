# UWM v3: Thermal PINN Integration, Complete Agent Prompt

Molds your existing UWM system into the thermal surrogate and hidden-state inference product.

**How to use:** open your EXISTING UWM repository (not an empty folder) in Antigravity, Cursor or Claude Code, and paste everything under COPY FROM HERE. Run it in four sessions (T1 to T4 in section 9). Review notes are at the end.

## COPY FROM HERE

# MISSION

Act as a Principal SciML engineer extending an EXISTING repository, `uwm` (Universal World Model and Generative Design Twin: JAX, Equinox, Diffrax, Optax; eleven layers; the DomainPack protocol; the design loop; the `ask` pipeline; API; visual reports). **Do not rewrite it.** Mold it into a **thermal physics-informed surrogate and hidden-state inference product** by adding two domain packs and the PINN, data, baseline, evaluation and benchmarking stack around them. This is not a language model; every output comes from physics, simulation, estimation and optimization that can be audited.

**Module A, `datacenter_thermal` (build first):**

- A1 Fast thermal surrogate: steady and transient temperature fields T(x,y,z,t) and peak rack or cold-plate hotspot temperature under varying IT load Q\_IT, supply air or coolant temperature T\_in, and flow rate m\_dot.
- A2 Virtual sensor and drift estimator: infer unmeasured hotspot temperatures and flag cooling degradation or faults from sparse rack and plant telemetry.

**Module B, `beverage_thermal` (build second):**

- B1 Transient product and pasteurization margin: core temperature T\_core(t) and accumulated Pasteurization Units (PU) in tunnel pasteurizers or plate heat exchangers, from external line temperatures and belt or flow speed.
- B2 Fouling and heat-transfer estimator: infer U(t) and fouling resistance R\_f(t) from inlet and outlet temperatures and flow rates.

Once integrated, the existing capabilities apply to these packs too: generative design with physics-guided diffusion, what-if campaigns, decisions, Decision Records, and a new answer type, **diagnose**.

# 0. NON-NEGOTIABLE RULES

1. All v2 rules stay in force: no stubs or TODOs; no hardcoded or fabricated numbers (every figure in docs and reports is read from `runs/` or `benchmarks/` output); never weaken a test to pass it; manifests for every run; float64 for physics and conservation tests; runtime and design-time budgets kept separate; library APIs verified from the installed version, never from memory.
2. **Additive migration.** Every existing test must still pass at every commit. No breaking change to a public API without a deprecation shim. Keep `docs/MIGRATION_LOG.md` current.
3. **One framework: JAX.** Implement all PINN code in JAX and Equinox (use `jax.jvp`, `jax.grad`, `jax.hessian` or forward-over-reverse; optax for Adam then L-BFGS). No PyTorch in the core. If a dataset ships PyTorch tensors, convert at ingestion. Reason: the design loop needs gradients through the surrogate for diffusion guidance, and two autodiff stacks double the maintenance.
4. **Verify every dataset claim before relying on it.** The dataset names, DOIs, licenses and contents in section 4 come from a planning document and may be wrong or out of date. For each: check the URL resolves, read the license, list the files, inspect the real schema, and record the verified facts in `docs/DATA_CARDS.md`. If something is missing or different, use the documented fallback and state that in every report that touched it. Synthetic data is allowed only as a labeled fallback or for analytic tests; every report states which data it used.
5. **Honest benchmarking.** Compare against baselines on identical splits. If the PINN loses, report that. PINNs are known to struggle with high-Peclet advection, turbulence and multi-scale stiffness; document where that happens rather than hiding it.
6. **Sign conventions.** Derive every energy balance with explicit signs in `docs/PHYSICS.md` and enforce it with an energy-conservation test. Do not copy sign conventions from this prompt unchecked.
7. **Validity envelopes.** Every pack declares operating bounds; queries outside them return an out-of-distribution warning, not a confident answer.
8. **Advisory only.** Outputs are recommendations and diagnoses. No direct actuation of any real plant. Setpoint recommendations pass the Layer 1 gatekeeper.

# 1. PHASE T0: AUDIT (no new code until finished)

1. Read the repository, run the full test suite, record the pass rate, and list the existing modules, public APIs, config style and CLI commands.
2. Verify installed versions of jax, equinox, diffrax, optax (check that `optax.lbfgs` exists), meshio, pyvista, lightgbm, mlflow, hydra, pydantic.
3. Write `docs/MIGRATION_PLAN.md`: the mapping in section 2 applied to the real file names, gaps, naming conflicts, risks, and the order of work. **Use existing names where they exist; paths in this prompt are targets.**

# 2. HOW THE THERMAL PRODUCT MAPS ONTO EXISTING UWM LAYERS

- **L1 Invariants and safety:** energy-balance residual checks; thermal limits (rack inlet temperature bound, minimum PU for pasteurization safety, maximum container surface temperature); monotone-fouling constraint; the gatekeeper clamps any recommended setpoint.
- **L2 Geometry:** rack-row and room geometry, container (can or bottle) geometry, mesh and coordinate handling; SDF-parameterized layout variables (containment, vent tiles, rack placement) for inverse design.
- **L3 Materials:** thermal properties (k, rho, cp), and fouling kinetics as an ODE (Kern-Seaton asymptotic model: R\_f(t) = R\_f\_inf \* (1 - exp(-t / tau))) used as the physics prior for B2.
- **L4 Physics:** the PINN lives here as a new `physics_pinn` mode beside the UDE: PDE residuals plus an optional small residual network.
- **L5 Assimilation:** virtual sensor. The PINN or lumped model is the process model inside the differentiable EKF or an ensemble filter; the innovation sequence is the fault signal; `surprise_metric` feeds diagnosis.
- **L6 Control:** setpoint optimization (supply temperature, flow, zone temperatures, belt speed) by MPC on the surrogate, minimizing energy subject to temperature and PU constraints.
- **L7 Memory:** fast loop for alarms, slow loop for trend and cleaning-schedule planning; episodic store of fault signatures.
- **L8 Symbolic bridge:** telemetry schema parsing, sensor-mapping, unit validation (pint plus pydantic), controlled-language questions.
- **L9 Generative design:** diffusion over layout, zone-profile and exchanger parameters, guided by gradients through the PINN surrogate.
- **L10 Campaign:** load, temperature and fault-injection sweeps; regime-holdout robustness; CVaR on peak temperature.
- **L11 Reporting:** extended with client proof cards, parity plots, hotspot error heatmaps, lead-time plots.

# 3. NEW MODULES (additive; adapt names to the audit)

```text
src/uwm/
  pinn/
    networks.py      # modified MLP, Fourier features, ensemble wrapper
    autodiff.py      # derivative helpers (jvp/hessian), tested against finite differences
    nondim.py        # non-dimensionalization and unscaling, round-trip tested
    losses.py        # composite loss, adaptive weights (NTK-based or GradNorm/SoftAdapt), causal weighting
    trainer.py       # Adam then L-BFGS, jit, checkpointing, early stop on validation residual
    collocation.py   # Sobol and Latin hypercube sampling, residual-adaptive refinement
    uq.py            # deep ensembles, conformal prediction intervals, calibration metrics
  data/
    fetch.py         # resumable downloads, checksums, offline cache
    loaders.py       # VTK/OpenFOAM (meshio, pyvista), Hugging Face, LBNL CSV, DWSIM exports
    splits.py        # regime, time and fault holdout splits with programmatic leakage assertions
  baselines/
    numerical_fdm.py     # SciPy FDM / Crank-Nicolson / solve_ivp reference solvers
    datadriven_ml.py     # JAX MLP and LightGBM/XGBoost on identical splits
    neural_operator.py   # small FNO or DeepONet baseline for CFD fields
  evaluation/
    metrics.py benchmark.py report.py
  tracking.py        # MLflow: git hash, dataset SHA-256, config, metrics
  packs/
    datacenter_thermal/   beverage_thermal/
configs/  datacenter_cfd.yaml datacenter_telemetry.yaml beverage_hx_pu.yaml   # Hydra + pydantic
```

# 4. REAL DATA (verify first, per rule 4)

**Track 1A, 3D CFD spatial surrogate.** Claimed: Hugging Face dataset `nvidia/PhysicsNeMo-Datacenter-CFD` (reported as Apache 2.0, with OpenFOAM setup and 3D thermal and airflow fields). Fallback: generate 50 to 100 steady or transient cases with OpenFOAM (`buoyantSimpleFoam` or `chtMultiRegionSimpleFoam`) on a parameterized rack-row geometry, IT load 5 to 40 kW per rack, inlet temperature 18 to 32 °C. Run OpenFOAM through Docker; if it cannot run on the host, document that and use a labeled reduced-order generator instead.

**Track 1B, cooling-plant telemetry and faults.** Claimed: LBNL Fault Detection and Diagnostics chiller plant dataset (Figshare DOI 10.6084/m9.figshare.22338244, faultdetection.lbl.gov; 1-minute data, a year of operation, seven fault types at several severities plus a fault-free baseline). Confirm that this dataset really matches, and record the true fault types, sampling rate, sensors and labels. Use the real fault labels. Train on fault-free data with sparse sensor subsets; test virtual-sensor reconstruction and detection lead time on held-out fault scenarios.

**Track 2, beverage.** (a) DWSIM headless runs of parametric counter-current heat exchanger and heating-zone flowsheets across flows, inlet temperatures and UA. (b) A 2D axisymmetric container finite-difference or Crank-Nicolson ground-truth solver with injected Gaussian noise and sensor drift. (c) LBNL boiler or chiller heat-transfer series only if verified suitable. DWSIM and FDM data are physics-simulated, not plant data; every report must say so, and the pilot guide must explain how real line data would be added.

CLI: `uwm fetch-data --track datacenter|beverage`, with checksums and an offline cache.

# 5. PHYSICS TO ENCODE (derive, check signs, then implement; `docs/PHYSICS.md`)

## 5.1 datacenter\_thermal

Energy equation in the air or coolant domain:

```text
R_energy = rho*cp*(dT/dt + u . grad T) - div(k_eff grad T) - q_rack(x,y,z,t) = 0
```

Velocity u is taken from the CFD data when available, or predicted jointly (jointly predicting u with continuity and momentum is optional and must be labeled experimental). Boundaries: Dirichlet at the inlet T = T\_supply(t); adiabatic walls and floor; rack exhaust or cold-plate flux q''\_IT(t). Peak hotspot is the maximum over rack surface points, evaluated on a dense grid at inference (use a smooth maximum inside training losses).

Lumped plant balance for telemetry inverse mode: write C\_th dT\_out/dt = (heat in) minus (heat out) with an explicit sign convention and the role of electrical power and efficiency worked out from first principles; the test is that a closed system with no load conserves energy. Hidden parameters (effective cooling capacity, fan or pump efficiency, heat-transfer degradation) are learnable and constrained to physical ranges.

Virtual sensor and drift: L5 filter with the surrogate as process model; fault flags from the innovation sequence using CUSUM or EWMA, with thresholds chosen on held-out healthy validation data only.

## 5.2 beverage\_thermal

Axisymmetric transient conduction in the container:

```text
rho*cp*dT/dt = k*( (1/r) d/dr(r dT/dr) + d2T/dz2 )
spray boundary: -k dT/dn = h_spray(zone) * (T_surface - T_zone(t))
axis: dT/dr = 0 at r = 0   (use the limit (1/r)d/dr(r dT/dr) -> 2 d2T/dr2 at r = 0)
```

Pasteurization Units, with t in minutes:

```text
PU = integral of 10^((T_cold(t) - T_ref)/z) dt,  defaults T_ref = 60 °C, z = 7 °C (configurable per product)
```

The cold spot is the argmin of T over the container, found numerically; do not hardcode its location. Treat PU either as an extra ODE state or by quadrature of the network output, and test it against an analytic case.

Heat exchanger, counter-current: dT1 = T\_h,in - T\_c,out, dT2 = T\_h,out - T\_c,in, LMTD = (dT1 - dT2)/ln(dT1/dT2), with the dT1 = dT2 limit handled (series expansion or `where`). Enforce the energy balance on both the hot and the cold side: m\_h*cp\_h*(T\_h,in - T\_h,out) = U(t)*A*LMTD, and likewise for the cold side. U(t) is a sub-network that is monotone non-increasing between cleaning events (cleaning events are inputs that reset it) and optionally follows the Kern-Seaton prior from L3. Fouling resistance R\_f(t) = 1/U(t) - 1/U\_0.

## 5.3 Composite loss

```text
L = w_data*MSE(T_pred, T_obs) + w_pde*MSE(R_pde, 0) + w_bc*MSE(R_bc, 0) + w_ic*MSE(R_ic, 0)
```

Use non-dimensionalization inside the network (scaled to \[0,1\] or \[-1,1\], unscaled to K, °C, W, PU at the output), adaptive loss weighting, causal weighting for transients, residual-adaptive collocation refinement, Adam then L-BFGS, and ensembles with conformal intervals for uncertainty.

# 6. QUESTIONS THE SYSTEM MUST NOW ANSWER (extend `ask`)

Answer types become: **design**, **decision**, **what-if**, **diagnose**. All produce a Decision Record with data provenance (dataset hashes and which data were real versus synthetic).

- **what-if:** raise supply air from 20 to 26 °C at 30 kW per rack: what is the maximum rack inlet temperature and the cooling-energy change, with intervals?
- **diagnose:** given 24 hours of chiller telemetry (CSV), is the plant degraded, which fault class is most likely, how early was it detectable, and how confident is the system?
- **design:** choose pasteurizer zone temperatures and belt speed to reach at least 25 PU at the cold spot with minimum energy and a maximum surface temperature limit; or propose rack layout and containment parameters minimizing peak inlet temperature (L9 diffusion guided by the PINN gradient, verified by the numerical solver).
- **decision:** when to clean a heat exchanger given R\_f(t) growth, energy loss and downtime cost.

Every recommendation is re-verified by the baseline numerical solver (the oracle) on held-out scenarios, and the surrogate-versus-solver gap is reported.

# 7. TESTS (three mandatory gates before any benchmark is trusted)

**Gate 1, unit (`tests/unit/`)**

- Autodiff first and second derivatives versus finite differences on T(x,t) = sin(pi x) exp(-alpha pi^2 t), relative error below 1e-6 in float64.
- Non-dimensionalization round trip; pydantic physical-unit checks; schema validation; LMTD limit case; PU quadrature; r = 0 axis limit.

**Gate 2, physics (`tests/physics/`)**

- PINN on 1D and 2D transient heat conduction with a closed-form Fourier solution: L2 relative error below 1.5 percent before any real dataset is touched.
- Axisymmetric cylinder conduction against its Bessel-series solution.
- Energy conservation for each balance; Hypothesis property tests: PU is non-negative, R\_f is monotone between cleanings, pure-diffusion temperature stays within boundary extrema.

**Gate 3, integration (`tests/integration/`)**

- Programmatic zero-leakage assertions: train and test sets disjoint by operating regime (for example train 10 to 25 kW per rack, test 30 to 40 kW; train healthy, test faulted), and a test that fails if the splits overlap.
- PINN versus pure MLP, LightGBM and the neural-operator baseline with only 20 percent of sensors, including the out-of-distribution regime.
- UQ calibration: empirical coverage of the nominal 90 percent interval.
- End to end: fetch, train, evaluate, benchmark, serve, and API inference, plus the full existing UWM suite.

# 8. ACCEPTANCE TARGETS (pre-registered, measured, never faked)

**Pre-registration:** after the baselines run (Phase T1 and T2) and BEFORE evaluating any PINN on the test set, write numeric pass thresholds into `docs/BENCHMARK_PROTOCOL.md` and commit it. Do not edit thresholds afterwards. Required measurements:

- Analytic benchmark L2 error below 1.5 percent.
- MAE, RMSE and max error in °C (and PU where relevant) for PINN versus every baseline on the same splits, in-distribution and out-of-distribution, plus the PDE residual norm.
- Peak hotspot error and hotspot error heatmaps.
- Interval coverage within 85 to 95 percent for the nominal 90 percent level.
- Fault detection: detection rate, lead time, and false alarms per day at a threshold fixed on healthy validation data.
- Fouling: R\_f(t) estimation error against ground truth under injected noise and drift.
- Latency p50, p95, p99 on one CPU core (and GPU if present), speedup versus the numerical solver at matched accuracy, and the break-even number of queries once training cost is included.
- Parameter count and memory footprint.

Anything missed is recorded in `docs/KNOWN_LIMITATIONS.md` with the measured value.

# 9. EXECUTION WORKFLOW (commit after each gate; no stopping for confirmation except genuine blockers)

**T0:** audit and migration plan (section 1).

**T1: foundation.** `pinn/`, `nondim`, `autodiff`, `losses`, `trainer`, `collocation`; `numerical_fdm` baseline; MLflow tracking; configs. Gates 1 and 2 pass. Existing tests green.

**T2: Module A, datacenter.** `fetch`, loaders, splits, verified data cards; baselines (MLP, LightGBM, neural operator); pre-register thresholds; train PINN surrogate; L5 virtual sensor and drift detection on LBNL data; the `datacenter_thermal` pack with its oracle; Gate 3 for this module.

**T3: Module B, beverage.** DWSIM and FDM data generation, `beverage_thermal` pack, PU and fouling estimation, Gate 3 for this module.

**T4: integration and delivery.** Extend `ask` with the four answer types, plug the surrogate into L9 diffusion design and L6 MPC, extend L11 reports, add CLI and API endpoints, all docs, Dockerfile and compose (API, MLflow, SQLite or Postgres), CPU and CUDA image variants, smoke test of every command, final report.

**CLI additions:** `uwm fetch-data`, `uwm train --config <yaml>`, `uwm benchmark --run-id <id> --compare-baselines`, `uwm diagnose --pack <name> --telemetry <file>`; existing `ask`, `adjust`, `compare`, `serve` keep working. **API additions:** `/v1/surrogate/predict`, `/v1/diagnose`, `/v1/calibrate`, with pydantic request and response contracts that check physical units.

**Reports** in `reports/<run_id>/`: `benchmark_summary.json` and `benchmark_report.md` generated entirely from the executed test set (dataset hash, hardware, split definition, seeds, all metrics above), plus parity plots, hotspot error heatmaps, and fault or fouling lead-time plots as high-DPI PNGs.

# 10. DOCUMENTATION DELIVERABLES

`docs/PHYSICS.md` (equations, sign conventions, assumptions, scaling, valid bounds), `docs/DATA_CARDS.md` (verified facts only), `docs/BENCHMARK_PROTOCOL.md` (splits, hardware, baselines, pre-registered thresholds so a buyer can audit every number), `docs/CLIENT_PILOT_GUIDE.md` (CSV or Parquet input schema, sensor-mapping checklist, on-prem or VPC Docker deployment, how to add real line data), `docs/MIGRATION_LOG.md`, plus updates to `ARCHITECTURE.md`, `DOMAIN_PACKS.md` and `KNOWN_LIMITATIONS.md`. Numbers in docs are inserted by `scripts/inject_benchmarks.py`.

# 11. FINAL REPORT

Files added or changed, existing-test status before and after, verified data facts and any dataset substitutions, benchmark tables (PINN versus baselines, with losses reported honestly), unmet targets, and the exact commands to reproduce each result.

## END OF PROMPT

---

# REVIEW NOTES (not part of the prompt)

**Decisions I made**

- The thermal spec asked for PyTorch; I moved it to JAX so it lives inside your built system and the diffusion design loop can use gradients through the surrogate. If you want PyTorch for the PINN anyway, say so and I will change the prompt, but expect a second stack to maintain.
- The old system is treated as existing code: the prompt starts with an audit and forbids rewriting.

**What I corrected or tightened in the thermal spec**

- Dataset names, DOI and contents are flagged as unverified claims the agent must check, with fallbacks.
- PU needs time in minutes; the cold spot is found, not assumed; the r = 0 singularity and the LMTD equal-difference limit are handled.
- The plant energy balance signs are derived and tested, not copied.
- Fouling is monotone between cleanings, not just dU/dt below a small epsilon; a Kern-Seaton prior is added.
- Added a neural-operator baseline, uncertainty calibration, fault-detection metrics (lead time, false alarms per day), break-even cost of training versus numerical solves, and pre-registered thresholds.

**Caveats**

- PINNs often lose to data-driven methods when plenty of data exists; their real advantages are sparse data, hidden-state inference and physical consistency. The prompt makes the agent report either outcome.
- DWSIM and FDM data are simulated; a real pilot needs the client's line or plant data.
- Run T1 to T4 as separate sessions and check each gate yourself before moving on.
