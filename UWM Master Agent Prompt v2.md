# UWM Master Agent Prompt v2

Universal World Model and Generative Design Twin

**How to use:** paste everything under COPY FROM HERE into your coding agent (Antigravity, Cursor, Claude Code) in an empty folder. Run it in three sessions (milestones M1 to M3 in section 8) rather than one shot; long one-shot runs drift. Review notes are at the end.

## COPY FROM HERE

# MISSION

Act as a Principal SciML and Distributed Systems Architect. Build, test, benchmark, document and package `uwm`, a hardware-agnostic, low-power world-model engine in Python (JAX, Equinox, Diffrax, Optax). It is NOT a language model. There is no token memorization; every answer comes from simulation, differentiable physics, state estimation and optimization that can be inspected and reproduced.

It does two jobs:

- **A. Digital twin (Layers 1-8):** a physics-informed, differentiable state-space engine that assimilates live telemetry, forecasts, and controls.
- **B. Generative Design-Build-Test-Adjust (Layers 9-11):** given a question (for example: design a sample collector for a rubble-pile asteroid; or which position-sizing policy survives a volatility shock), generate candidate designs or actions with diffusion, build a twin for each, test them across many randomized simulations, adjust, verify against a higher-fidelity oracle, and present the result visually in a Decision Record.

# 0. NON-NEGOTIABLE RULES

1. No stubs, no TODOs, no mock layers. Every layer performs real computation. If a layer is genuinely not applicable to a domain pack, the pack declares it inactive with a documented reason; it is never faked.
2. No hardcoded results. Every number in docs, reports and the final summary is produced by code and read from `runs/*/metrics.json` or `benchmarks/*.json`. Docs are filled by `scripts/inject_benchmarks.py`.
3. Never weaken a test to make it pass. If a target in section 9 is not met after honest effort, record it in `docs/KNOWN_LIMITATIONS.md` with the measured value.
4. Reproducibility: explicit PRNG key discipline, every run writes a manifest (git hash, seeds, library versions, config hash, device).
5. Precision: float32 by default for runtime; physics and conservation tests run with `jax_enable_x64=True`.
6. Two compute regimes, never mixed in budgets: **runtime tick** (Layers 1-8, under 10 ms per tick on one CPU core, under 100,000 parameters total) and **design time** (Layers 9-11, seconds to minutes, larger budgets allowed).
7. Scope honesty: universal means a composable framework plus domain packs. Claims are only valid inside the validated envelope of the shipped packs. Out-of-envelope queries must return a clear out-of-distribution warning, not a confident answer.
8. Do not assume library APIs from memory. Check installed versions and read their docs or source before using them (Diffrax, Equinox and Optax APIs change). Pin versions that you verified work.

# 1. CORE CONTRACT

**`WorldState`** (immutable `equinox.Module`, a JAX PyTree, shared by all layers):

- `position`, `velocity`, `energy_temp`
- `geometry_latent` (DeepSDF latent)
- `material_props` (stiffness, conductivity, degradation factor)
- `boundary_params` (gravity mu, drag, stress and temperature limits)
- `control_action`
- `surprise_metric` (epistemic uncertainty / free-energy prediction error)
- `aux` (domain-specific PyTree supplied by the pack), `time`, `mode`

Field semantics are defined per domain pack (for a trading pack, position means inventory and price state), but shapes and dtype are fixed by the pack's `StateSpec`.

**`DomainPack` protocol** (`src/uwm/core/domain.py`): a pack provides `state_spec`, `dynamics(state, action, params)`, `constraints`, `objectives`, `scenario_sampler(key, n)`, `design_space` (parameter bounds, SDF family if any), `oracle` (higher-fidelity simulator) and `renderers`. Layers and the design loop talk only to this protocol, which is what makes the engine reusable.

# 2. THE EIGHT TWIN LAYERS (runtime stack, at most 100k parameters in total)

**Layer 1: Math and Invariants** (`layers/math_invariants.py`, at most 5k params)

- Physics-informed KAN (B-spline basis) for compact function approximation and symbolic formula extraction (prune, then fit closed forms).
- **Runtime Assurance Gatekeeper** (simplex architecture): checks every control action against energy bounds, stress and thermal limits, and actuator limits using a control barrier function plus interval bound propagation through the one-step model. Unsafe actions are projected to the nearest safe action or replaced by a verified baseline controller. Be explicit in docs that this is runtime assurance, not a formal proof of the full system.

**Layer 2: Geometry and Symmetry** (`layers/geometry_spatial.py`, at most 40k params)

- E(3)-equivariant encoder implemented from scratch in JAX (EGNN-style message passing: invariant scalars, equivariant vectors). No e3nn dependency.
- DeepSDF auto-decoder f(x, z) giving signed distance, trained on a procedural shape family (CSG with smooth-min blending of primitives such as scoops, tubes, brush wheels, claws) so no external dataset is needed. Utilities: marching cubes mesh extraction, volume, mass, minimum wall thickness, centre of mass and inertia from the SDF.
- Gradient-based inverse design: optimize z under torque, mass and stress constraints.

**Layer 3: Materials and Chemistry** (`layers/materials_chem.py`, at most 10k params)

- Degradation surrogate (stiffness decay, conductivity change) coupled to reaction or thermal kinetics via Diffrax. Use an implicit stiff solver (for example Kvaerno5) for stiff kinetics, not Tsit5. Verify mass conservation.

**Layer 4: Continuum Dynamics, Universal Differential Equation** (`layers/physics_ude.py`, residual NN at most 5k params)

- Exact closed-form Newtonian or Hamiltonian terms plus a small residual MLP discovering unmodeled forces (drag, radiation pressure, irregular gravity). Use `diffrax.diffeqsolve`; Tsit5 for the general case and a symplectic or leapfrog-type integrator for the conservative-only mode.
- Residual is regularized to stay small so the physics prior dominates.

**Layer 5: Perception and Assimilation** (`layers/kalman_observer.py`, at most 15k params)

- JEPA-style latent encoder trained with a predictive objective in latent space and VICReg-style variance and covariance regularization, no reconstruction of raw noise.
- Differentiable EKF (and an ensemble option) that fuses model prediction and noisy telemetry, handles dropouts and delayed measurements, and outputs `surprise_metric` as normalized innovation squared plus ensemble disagreement.

**Layer 6: Control** (`layers/koopman_control.py`, at most 20k params)

- DeepKoopman operator (z' = Kz + Bu) with reconstruction, linearity and multi-step prediction losses, plus LQR and a short-horizon MPC. Fast counterfactual rollouts via `vmap`. Active-inference style cost: expected cost plus expected surprise.

**Layer 7: Hierarchical Time and Memory** (`layers/hierarchical_memory.py`, at most 5k params)

- Fast reflex loop (100 Hz) for stabilization and anomaly reaction; slow planning loop (1 Hz) for horizon forecasts. Episodic causal store of (state, shock, action, outcome) tuples with retrieval by state similarity; used to seed planning and detect repeated failure patterns.

**Layer 8: Symbolic Bridge** (`layers/symbolic_bridge.py`, no learned params)

- Deterministic, grammar-based command and telemetry parser (Lark or hand-written), with unit handling via `pint`. Input such as `ALERT: solar_flare=HIGH, drag_delta=+25%, max_temp=450K` becomes a typed, validated update to `boundary_params`. Unknown or ambiguous input returns a structured error with the closest valid forms. It never guesses. (Quantization is a deployment option handled in `core/export.py`, not part of this layer.)

**Master runtime** (`engine/world_twin.py`): bind Layers 1-8 into a JIT-compiled `system_tick(state, raw_event, noisy_sensor)`. Include shadow mode (twin runs beside a live or replayed stream, no actuation), counterfactual what-if rollouts, and a fault-injection harness.

# 3. DESIGN-TIME LAYERS (generative extension)

**Layer 9: Generative Design Engine** (`layers/generative_design.py`, score network at most 300k params)

- **Latent diffusion over the design space.** A design is x = \[normalized parametric variables, SDF latent z\]. Do not diffuse raw 3D voxels. The network is a conditional MLP-ResNet with FiLM conditioning on the requirement vector c (targets, limits, environment summary).
- Implement flow matching (rectified flow) as the default sampler for few-step CPU sampling, and DDPM/DDIM with cosine schedule as the alternative. Use classifier-free guidance on c.
- **Physics-guided sampling:** at each step form the clean-sample estimate x0\_hat, evaluate the differentiable twin objective J(x0\_hat), and add its gradient as guidance (Tweedie-style). After each step, project onto hard constraints (bounds, manufacturability: minimum wall thickness, mass budget, Layer 1 limits).
- **Self-improving training without external data:** (1) sample random designs from the pack's design space, (2) simulate them in the twin, (3) train the diffusion model on constraint-satisfying, high-reward designs with reward weighting, (4) iterate (cross-entropy-method style). Keep a quality-diversity archive (MAP-Elites) so the output is a diverse set, not one mode.
- Required test: the sampler recovers a known toy distribution (2D mixture) and guided sampling raises constraint satisfaction over unguided.

**Layer 10: Simulation Campaign and Verification** (`layers/campaign.py`)

- Batched Monte Carlo with `vmap` and `pmap`/`shard_map` when multiple devices exist. Domain randomization from the pack's `scenario_sampler`.
- Metrics per design: mean, quantiles, CVaR (tail risk), probability of meeting each requirement, constraint violations, and a failure log.
- Failure-mode mining: cluster failed scenarios and report which parameter regions cause them.
- Sensitivity analysis via gradients (and Sobol indices on a sample budget) to show which parameters drive outcomes.
- **Multi-fidelity verification:** the top-k designs are re-run in the pack's higher-fidelity oracle on held-out scenarios; report the surrogate-versus-oracle gap. A design is only called verified if the gap is inside the stated tolerance.

**Layer 11: Visual Reporting** (`layers/visual_report.py`)

- Produces a self-contained `report.html` (inline Plotly) plus PNG/GIF exports: interactive 3D mesh of the design (marching cubes from the SDF), animated trajectory or contact replay, convergence curves by iteration, Pareto front, requirement-satisfaction bars with confidence intervals, sensitivity tornado chart, uncertainty fan charts, and a gallery of the worst failure replays.
- `/dashboard` (served by the API) streams live twin state and campaign progress over WebSocket using vanilla JS and Plotly.

# 4. THE DESIGN-BUILD-TEST-ADJUST LOOP (`engine/design_loop.py`)

1. **Generate** N candidates from the conditional diffusion model, conditioned on the compiled Mission Spec.
2. **Gate:** Layer 1 limits and geometry validity (watertight, manufacturable).
3. **Build:** instantiate a twin per candidate (WorldState, materials, SDF geometry, controller).
4. **Test:** run the randomized campaign (Layer 10).
5. **Rank:** Pareto plus constraint-violation ordering plus CVaR; identify failure modes.
6. **Adjust**, using whichever moves the objective most: (a) gradient-guided resampling through the differentiable twin, (b) refit the diffusion model on elites, (c) local latent gradient refinement, (d) widen or narrow domain randomization where the design is brittle.
7. **Stop** on convergence (improvement below tolerance for K rounds) or budget.
8. **Verify** the top-k with the oracle on held-out scenarios, then **Report** (Layer 11).

The loop logs every iteration so the report can show how the design improved and why.

# 5. DOMAIN PACKS (ship two fully working, plus a template)

## 5.1 Pack `asteroid_sampler` (physical design and action)

- **Environment:** small-body rotating frame (default Bennu-like: GM about 4.9 m^3/s^2, radius about 245 m, spin period about 4.3 h; all configurable). Point-mass gravity plus learned irregular-gravity residual (Layer 4), centrifugal and Coriolis terms, solar radiation pressure, thruster noise, navigation error from the Kalman covariance. Procedurally generated rubble-pile surface (ellipsoid plus boulders, slope map).
- **Mission phases:** approach and descent corridor, touch-and-go contact, sampling (gas burst or mechanical drive), back-away ascent.
- **Contact and regolith:** soft-contact normal force with cohesion and a penetration-resistance law; randomized cohesion, grain-size distribution (power law), boulder density, slope, friction.
- **Design vector:** sampler head geometry (SDF latent), aperture, arm length and stiffness, gas pressure and pulse length, contact-velocity profile, hardware mass.
- **Objectives:** maximize probability that collected mass meets the requirement (default at least 60 g; configurable), minimize hardware mass, minimize peak contact force, bounce and tip-over probability, and thermal margin violations. **Constraints:** minimum wall thickness, mass budget, peak force limit, actuator limits.
- **Fidelity ladder:** a differentiable reduced-order sampling-yield surrogate (at most 30k params) for the design loop, trained on and checked against an oracle: a JAX particle-based granular simulator (spheres, spring-dashpot contact with cohesion, uniform-grid neighbor search, up to about 5k particles, short horizon). Report the surrogate-oracle gap.
- **Actions this pack answers:** which descent profile, which contact speed, abort or proceed under a surprise event, and which of two designs to fly.

## 5.2 Pack `trading_sim` (decision and action under uncertainty; simulation only)

- **Twin:** latent fair value (mean-reverting or regime-switching) observed through noisy prices; a Hawkes or Poisson order-flow model; spread, square-root market impact, fees, latency; Layer 4 residual learns drift the physics-style prior misses; Layer 5 filters latent value and regime; Layer 3 is declared inactive.
- **Design vector:** strategy parameters (signal thresholds, inventory skew, sizing rule, stop logic). Diffusion proposes parameter sets; Layer 1 gatekeeper enforces position limits, loss limits, and a kill-switch.
- **Evaluation:** PnL distribution, CVaR, max drawdown, turnover, deflated Sharpe ratio, walk-forward and purged cross-validation; synthetic data by default, optional user CSV for calibration. Must include a test proving no look-ahead leakage and a test of the accounting identity (PnL equals change in cash plus marked inventory).
- **Scope limit:** backtest and paper simulation only; no broker connectivity; the output is simulation evidence, not financial advice, and every report says so.

## 5.3 Pack template (`packs/_template/`)

A documented skeleton and a how-to (`docs/DOMAIN_PACKS.md`) showing how to add a pack such as a robotic gripper or a drone, with a validation checklist.

# 6. QUESTION-TO-ANSWER PIPELINE (`engine/ask.py`)

The user asks a question; the system processes, builds, tests and shows the answer visually.

1. **Compile:** a Mission Spec (pydantic schema with units) comes from either a YAML file or the controlled-language grammar in Layer 8. Example: `uwm ask 'design a sample collector for a 500 m rubble-pile asteroid, at least 60 g, contact speed below 0.2 m/s, mass below 5 kg'`. The compiled spec is always echoed back; `--confirm` stops for approval. Phrasings the grammar does not support return the closest valid templates, never a guess. (An external language front-end may be plugged in at the edge, off by default, and its output must pass the same schema validation.)
2. **Select** the domain pack and the answer type: **design** (artifact), **decision** (action or trade with outcome distribution), or **what-if** (counterfactual comparison).
3. **Run** the design loop or the counterfactual campaign.
4. **Verify** with the oracle and the out-of-distribution check.
5. **Deliver a Decision Record** in `runs/<id>/`: `decision.json`, `report.html`, plots and replays, `manifest.json`. The record contains the interpreted spec, the recommendation, outcome distribution with CVaR, probability of meeting each requirement with confidence intervals, validity envelope, assumptions, top failure modes, sensitivity, and the reproduction command.
6. Support follow-ups: `uwm adjust <run_id> --set aperture=+10% --rerun` re-tests an edited design; `uwm compare <run_a> <run_b>`.

# 7. REPOSITORY STRUCTURE

```text
universal-world-model/
├── pyproject.toml            # pinned, verified deps; console script `uwm`
├── Dockerfile                # multi-stage CPU/edge image
├── docker-compose.yml        # twin runtime + telemetry replay + dashboard
├── README.md
├── docs/
│   ├── ARCHITECTURE.md       # math of WorldState, gradient/constraint flow across layers
│   ├── LAYER_GUIDES.md       # per layer: problem, equations, I/O, how to customize
│   ├── DESIGN_LOOP.md        # diffusion, guidance, campaigns, verification
│   ├── DOMAIN_PACKS.md       # how to add a pack
│   ├── DEPLOYMENT.md         # Docker, jax.export (StableHLO) AOT, optional ONNX, edge tuning
│   └── KNOWN_LIMITATIONS.md  # honest gaps and measured shortfalls
├── src/uwm/
│   ├── core/    (state.py, domain.py, export.py, manifest.py)
│   ├── layers/  (math_invariants, geometry_spatial, materials_chem, physics_ude,
│   │             kalman_observer, koopman_control, hierarchical_memory,
│   │             symbolic_bridge, generative_design, campaign, visual_report)
│   ├── packs/   (asteroid_sampler/, trading_sim/, _template/)
│   ├── engine/  (world_twin.py, design_loop.py, ask.py, api.py)
│   └── cli.py   # train | simulate | inverse-design | ask | adjust | compare | serve
├── examples/    # asteroid_sampler_demo, trading_demo, whatif_demo (runnable)
├── scripts/     # inject_benchmarks.py
├── benchmarks/  # latency_memory.py, assimilation_gain.py, design_loop_gain.py
└── tests/       # unit/, invariants/, integration/, packs/
```

Export: use `jax.export` (StableHLO) as the primary edge path. ONNX is best-effort; if it fails for a layer, document which and why.

# 8. EXECUTION WORKFLOW (autonomous; commit after each gate)

**Step 0: Plan.** Write `docs/PLAN.md` with module interfaces and test plan. Verify library versions and APIs. No code before this.

**M1: Twin core**

1. Environment, `pyproject.toml`, device check.
2. `core/` and Layers 1-8, each with unit tests written alongside.
3. `world_twin.py` with `system_tick`, shadow mode, fault injection.
4. Gate: unit, invariant and end-to-end twin tests pass; latency and parameter audit recorded.

**M2: Design engine plus asteroid pack** 5. Layers 9-11 and `design_loop.py`. 6. `asteroid_sampler` pack including the granular oracle and surrogate calibration. 7. Gate: toy-diffusion test, guidance test, full DBTA run produces a Decision Record with visuals.

**M3: Pipeline, trade pack, delivery** 8. `ask.py`, grammar, CLI, FastAPI (`/v1/ask`, `/v1/tick`, `/v1/inverse-design`, `/health`, `/ws/twin`, `/dashboard`). 9. `trading_sim` pack and its leakage and accounting tests. 10. Benchmarks, `inject_benchmarks.py`, all docs, examples. 11. Dockerfile build, smoke test of every CLI command, final report.

Work without stopping for confirmation. Stop only for genuine blockers (missing credentials, unavailable hardware), and then report precisely what is needed.

# 9. ACCEPTANCE TARGETS (measure and report; never fake)

- All tests pass under `pytest -v`.
- Conservative-only UDE in x64: relative energy drift below 1e-6 over 100 orbits.
- E(3) equivariance error below 1e-5 in float32 on random rotations (property-based tests with Hypothesis); gradient checks pass with `jax.test_util.check_grads` on every differentiable layer.
- Gatekeeper fuzz: zero limit-violating actions emitted over 100,000 random actions.
- Assimilation: at least 50 percent lower position RMSE than uncalibrated physics in the unmodeled-force scenario with noisy sensors.
- Koopman 100-step rollout relative error below 5 percent on held-out trajectories.
- Diffusion: toy-distribution MMD below a documented threshold; guided sampling at least doubles constraint-satisfaction rate versus unguided on the asteroid pack (or the shortfall is documented).
- DBTA loop: best-so-far objective improves from round 1 to the final round; top designs beat a random-search baseline at equal simulation budget (report both).
- Oracle verification: surrogate-oracle gap reported for the top-k; designs outside tolerance are labeled unverified.
- Runtime: p95 tick latency under 10 ms on one CPU core; runtime stack under 100k parameters; memory footprint reported.
- Trading pack: leakage test and accounting identity test pass; deflated Sharpe reported; kill-switch test passes.
- Every `uwm ask` run writes `decision.json`, `report.html`, and `manifest.json`.

# 10. FINAL REPORT FORMAT

A concise summary: files created, test results, measured benchmark numbers, unmet targets with measured values, three example Decision Records (asteroid design, a trade decision, a what-if), and the exact commands to run each.

## END OF PROMPT

---

# REVIEW NOTES (not part of the prompt)

**What I fixed from v1**

- Universal claim narrowed to framework plus packs, with out-of-distribution warnings instead of confident extrapolation.
- Tsit5 is not suited to stiff kinetics, so Layer 3 now uses an implicit solver.
- The clamp-based safety layer became runtime assurance (barrier function plus bound propagation plus verified fallback), honestly described as not a formal proof.
- Layer 8 was changed from BPE and ternary quantization to a grammar parser with units; quantization moved to export. This is what actually gives zero-hallucination behavior.
- ONNX from JAX is brittle, so `jax.export` (StableHLO) is primary.
- Packaging used `python -m src.cli`; it is now a proper `src/uwm` package with a console script.
- Added rules against hardcoded benchmark numbers and weakened tests, x64 for physics tests, and separate runtime versus design-time budgets.

**What I added**

- Layers 9-11: latent diffusion or flow matching with physics-reward guidance and constraint projection, campaign engine with CVaR, failure mining and multi-fidelity oracle verification, and visual reporting.
- The Design-Build-Test-Adjust loop and the Question-to-Answer pipeline with a Decision Record that covers design, trade and what-if answers.
- DomainPack protocol, with the asteroid sampler and a simulation-only trading pack.

**Caveats to know**

- Free-form English cannot be understood without a language model. The core uses a controlled grammar and a YAML spec; an optional external front-end can sit at the edge and must emit the same validated schema.
- The asteroid results are only as good as the regolith model and the granular oracle; the surrogate-oracle gap is the number to trust, and real hardware decisions need high-fidelity DEM and test-bed validation.
- Trading output is simulation evidence, not advice, and backtests overfit easily; hence walk-forward, purged validation and deflated Sharpe.
- This is a very large build. Running M1, M2 and M3 as separate sessions will give much better quality than one pass.
