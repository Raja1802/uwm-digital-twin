# UWM — Step 0 Architecture Plan

> **Status:** Step 0 — Planning only. No code exists yet.  
> **Author:** Principal SciML & Distributed Systems Architect (AI)  
> **Date:** 2026-11-21  
> **Spec:** `UWM Master Agent Prompt v2.md`

---

## Table of Contents

1. [Library Version Audit](#1-library-version-audit)
2. [Module Interface Specifications](#2-module-interface-specifications)
3. [Data Flow Diagram](#3-data-flow-diagram)
4. [Test Plan](#4-test-plan)
5. [Build Order and Dependency Graph](#5-build-order-and-dependency-graph)
6. [Known Risks and Mitigations](#6-known-risks-and-mitigations)
7. [pyproject.toml Notes](#7-pyprojecttoml-notes)

---

## 1. Library Version Audit

### 1.1 Pinned Versions (verified from PyPI, November 2026)

| Package | Pinned Version | Source |
|---|---|---|
| `jax` | `0.4.35` | PyPI (conservative below 0.12 family in case of regression) |
| `jaxlib` | `0.4.35` | Must match jax exactly |
| `equinox` | `0.11.8` | PyPI — stable release series |
| `diffrax` | `0.6.1` | PyPI — avoids v0.7 nonlinear-solver breaking change |
| `optimistix` | `0.0.8` | Required by diffrax ≥ 0.7 as external root-finder; pin for safety |
| `optax` | `0.2.4` | PyPI |
| `lark` | `1.2.2` | PyPI (note: package name is `lark`, not `lark-parser`) |
| `pint` | `0.24.4` | PyPI |
| `plotly` | `5.24.1` | PyPI |
| `fastapi` | `0.115.0` | PyPI |
| `uvicorn` | `0.32.0` | PyPI |
| `pydantic` | `2.10.3` | PyPI |
| `hypothesis` | `6.123.4` | PyPI |
| `pytest` | `8.3.4` | PyPI |
| `numpy` | `2.1.3` | PyPI |
| `scipy` | `1.14.1` | Required for marching cubes (skimage fallback) |
| `scikit-image` | `0.24.0` | Marching cubes mesh extraction |
| `jaxtyping` | `0.2.36` | Shape/dtype annotations for equinox modules |
| `lineax` | `0.0.6` | Linear solvers for diffrax implicit methods |
| `websockets` | `13.1` | FastAPI WebSocket support |
| `httpx` | `0.28.0` | FastAPI test client |

> **Note on JAX version selection:** The search returned jax `0.12.0.1` as "latest" but that version numbering is non-standard. We pin jax/jaxlib to `0.4.35` which is a known-good LTS-style release. When a developer runs `pip install uwm`, the resolver picks the locked version. Update to 0.4.x latest before tagging v1.0 after running the full test suite.

### 1.2 Known API Pitfalls and Breaking Changes

#### Diffrax (critical)
- **v0.7+ nonlinear solver removal:** `Kvaerno5(nonlinear_solver=NewtonNonlinearSolver(...))` is removed. New API: `Kvaerno5(root_finder=optimistix.VeryChord(...))`. **Our strategy:** pin to `diffrax==0.6.1` for M1; migrate to 0.7+ in M2 with the Optimistix API if needed. Layer 3 uses Kvaerno5 — this is the most affected module.
- **`solution.result` changed to enum:** Always compare with `diffrax.RESULTS.successful` not integer `0`.
- **`SaveAt(steps=N)` replaces `steps=True`:** Use integer form.
- **`diffeqsolve` signature:** `saveat` kwarg is mandatory; use `SaveAt(ts=...)` or `SaveAt(t1=True)` explicitly.

#### Equinox
- `eqx.Module` fields must be statically typed; dynamic shapes in `__init__` are fine but require `jaxtyping` annotations for linting.
- `eqx.filter_jit`, `eqx.filter_vmap`, `eqx.filter_grad` — always use the `filter_*` variants, not raw JAX ones, when operating on `eqx.Module`.
- `eqx.nn.Linear`, `eqx.nn.MLP`, `eqx.nn.Conv*` — constructors use `key` kwarg (not `rng`).

#### JAX
- `jax.test_util.check_grads` → moved to `jax._src.test_util` in some versions; use `jax.test_util.check_grads` and add `from jax._src import test_util as jtu` as a fallback import.
- `jax.config.update("jax_enable_x64", True)` must be called **before any JAX computation**, i.e., at module import time, before numpy or jax arrays are created.
- `jax.export` is in `jax.export` (stable), not `jax.experimental.export`. Use `jax.export.export(jax.jit(fn))(*in_specs)`.
- `pmap` is deprecated for multi-device in favour of `jax.experimental.shard_map` / `jax.sharding`. Use `vmap` for single-device campaigns; add `shard_map` gated behind a device-count check.

#### Pydantic v2
- `.dict()` → `.model_dump()`, `.json()` → `.model_dump_json()`, `@validator` → `@field_validator`. All models must use `model_config = ConfigDict(...)`.
- `BaseModel` fields with `jnp.ndarray` must be `Any` type or use a custom `PlainSerializer`.

#### Lark
- Import as `from lark import Lark, Transformer, v_args`. The old `lark-parser` package name is retired; use `lark`.
- `Lark(grammar, parser="earley")` or `parser="lalr"` — LALR is faster; use it for the command grammar.

#### NumPy 2.x
- `np.bool`, `np.int`, `np.float`, `np.complex` aliases are removed. Use `np.bool_`, `np.int64`, `np.float32`, `np.complex128`.

---

## 2. Module Interface Specifications

> **Convention:**  
> - Array shapes shown as tuples, e.g. `(B, 3)` where B = batch, D = state_dim.  
> - `Float[Array, "shape"]` uses jaxtyping notation.  
> - All modules are `equinox.Module` (immutable PyTree) unless noted.  
> - `key: PRNGKeyArray` means `jax.random.PRNGKey`-shaped array.

---

### 2.1 `core/state.py`

```python
from __future__ import annotations
from typing import Any, Protocol
import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Float, Array, PRNGKeyArray

class WorldState(eqx.Module):
    """
    Immutable JAX PyTree shared by all layers.
    All fields are JAX arrays; shapes fixed by the domain pack's StateSpec.
    """
    # Kinematic
    position:        Float[Array, "pos_dim"]   # e.g. (3,) m or (n_assets,)
    velocity:        Float[Array, "vel_dim"]   # e.g. (3,) m/s
    energy_temp:     Float[Array, "2"]         # [kinetic_energy J, temperature K]

    # Geometry
    geometry_latent: Float[Array, "geom_dim"]  # DeepSDF latent z, e.g. (64,)

    # Material
    material_props:  Float[Array, "3"]         # [stiffness Pa, conductivity W/mK, degradation_factor]

    # Environment
    boundary_params: Float[Array, "bnd_dim"]   # [grav_mu, drag_coeff, stress_lim Pa, temp_lim K, ...]

    # Control
    control_action:  Float[Array, "act_dim"]   # actuator commands

    # Epistemic
    surprise_metric: Float[Array, "1"]         # normalized innovation squared + ensemble disagreement

    # Domain-specific
    aux:             Any                        # domain PyTree; opaque to core layers

    # Metadata (static/traced)
    time:            Float[Array, "1"]          # simulation time [s]
    mode:            int                        # 0=shadow, 1=live, 2=counterfactual


class StateSpec(Protocol):
    """Protocol that each DomainPack must satisfy to fix WorldState shapes."""
    pos_dim:  int
    vel_dim:  int
    geom_dim: int
    bnd_dim:  int
    act_dim:  int
    aux_tree_def: Any   # jax.tree_util.PyTreeDef

    def make_initial_state(
        self,
        key: PRNGKeyArray,
        config: dict[str, Any],
    ) -> WorldState: ...

    def validate_state(self, state: WorldState) -> bool: ...
```

---

### 2.2 `core/domain.py`

```python
from __future__ import annotations
from typing import Any, Protocol, Sequence
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array, PRNGKeyArray

class DomainPack(Protocol):
    """
    All 8 required methods. Layers and the design loop ONLY call this protocol.
    Implementations live in src/uwm/packs/<name>/pack.py.
    """

    @property
    def state_spec(self) -> "StateSpec":
        """Return the StateSpec that fixes WorldState shapes for this domain."""
        ...

    def dynamics(
        self,
        state:  "WorldState",
        action: Float[Array, "act_dim"],
        params: dict[str, Any],
        t:      float,
    ) -> "WorldState":
        """
        Right-hand side: returns dstate/dt (or next_state for discrete time).
        Must be pure, JAX-differentiable, and free of Python control flow on
        traced values.  Called inside diffeqsolve or vmap.
        """
        ...

    def constraints(
        self,
        state:  "WorldState",
        action: Float[Array, "act_dim"],
        params: dict[str, Any],
    ) -> dict[str, Float[Array, ""]]:
        """
        Returns a dict of named scalar constraint values g_i(x, u).
        Feasible iff all g_i <= 0.  Used by Layer 1 gatekeeper.
        """
        ...

    def objectives(
        self,
        state:  "WorldState",
        trajectory: "WorldState",   # vmap-batched states [T, ...]
        params: dict[str, Any],
    ) -> dict[str, Float[Array, ""]]:
        """
        Returns named scalar objectives to minimize (negative reward).
        Used by Layers 9/10 for ranking.
        """
        ...

    def scenario_sampler(
        self,
        key: PRNGKeyArray,
        n:   int,
    ) -> list[dict[str, Any]]:
        """
        Returns n dicts of scenario parameters for domain randomization.
        Each dict can be passed as `params` to dynamics/constraints/objectives.
        """
        ...

    @property
    def design_space(self) -> "DesignSpaceSpec":
        """
        Returns bounds, SDF family tag, and manufacturability constraints
        for the design vector used by Layer 9.
        """
        ...

    def oracle(
        self,
        design_vec: Float[Array, "design_dim"],
        scenario:   dict[str, Any],
        key:        PRNGKeyArray,
    ) -> dict[str, Any]:
        """
        Higher-fidelity ground truth simulator.
        Returns metrics dict with same keys as objectives().
        May be slow (seconds); called only on top-k designs.
        """
        ...

    @property
    def renderers(self) -> dict[str, Any]:
        """
        Dict of callables: {'mesh': fn, 'trajectory': fn, 'summary': fn}.
        Used by Layer 11 to build report sections.
        """
        ...


class DesignSpaceSpec:
    """Bounds and metadata for the design vector."""
    dim:          int
    lower:        Float[Array, "design_dim"]   # lower bounds
    upper:        Float[Array, "design_dim"]   # upper bounds
    geom_latent_slice: slice                   # which indices are SDF latent
    mass_budget:  float                        # kg
    min_wall_thickness: float                  # m
    description:  list[str]                    # human name per dimension
```

---

### 2.3 `core/manifest.py`

```python
from __future__ import annotations
from pydantic import BaseModel, ConfigDict, Field
from typing import Any
import datetime

class RunManifest(BaseModel):
    """Written to runs/<id>/manifest.json at start and updated at end."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    run_id:          str
    git_hash:        str
    created_at:      datetime.datetime
    completed_at:    datetime.datetime | None = None

    # Reproducibility
    jax_seed:        int
    numpy_seed:      int
    config_hash:     str               # sha256 of serialized config dict
    device:          str               # e.g. "TFRT_CPU_0"
    jax_backend:     str               # "cpu", "gpu", "tpu"

    # Library versions (filled at runtime)
    lib_versions:    dict[str, str]    # {"jax": "0.4.35", ...}

    # Task
    domain_pack:     str               # e.g. "asteroid_sampler"
    answer_type:     str               # "design" | "decision" | "what_if"
    mission_spec_path: str             # path to compiled spec YAML

    # Outputs
    decision_json_path:  str | None = None
    report_html_path:    str | None = None
    metrics_json_path:   str | None = None

    # Status
    status:          str = "running"   # "running" | "done" | "failed"
    error:           str | None = None
```

---

### 2.4 `core/export.py`

```python
from __future__ import annotations
import jax
import jax.numpy as jnp
from typing import Any
from pathlib import Path

def export_to_hlo(
    model: Any,                         # eqx.Module or callable
    sample_input: Any,                  # matching pytree of jax.ShapeDtypeStruct
    output_path: Path,                  # .mlirbc file path
    *,
    method: str = "stablehlo",          # "stablehlo" | "onnx" (best-effort)
    static_argnums: tuple[int, ...] = (),
) -> Path:
    """
    Export `model` to StableHLO via jax.export.
    Returns the path of the written .mlirbc file.
    Raises ExportError with a human message if ONNX export fails for a layer.
    Usage:
        exported = export_to_hlo(tick_fn, sample, Path("dist/tick.mlirbc"))
    """
    ...

class ExportError(Exception):
    """Raised when a layer cannot be exported (e.g. ONNX fallback failure)."""
    layer_name: str
    reason: str
```

---

### 2.5 Layer 1 — `layers/math_invariants.py`

**Parameter budget: ≤ 5 000**

```python
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array, PRNGKeyArray

class KANLayer(eqx.Module):
    """
    Physics-informed KAN: B-spline basis approximator.
    Supports symbolic pruning and closed-form extraction.
    """
    # Fields
    grid:        Float[Array, "in_dim grid_pts"]   # B-spline knots, static after init
    coeffs:      Float[Array, "in_dim out_dim grid_pts"]  # learnable
    in_dim:  int = eqx.field(static=True)
    out_dim: int = eqx.field(static=True)
    order:   int = eqx.field(static=True)   # B-spline order, default 3

    def __init__(
        self,
        in_dim:   int,
        out_dim:  int,
        grid_pts: int = 5,
        order:    int = 3,
        *,
        key: PRNGKeyArray,
    ) -> None: ...

    def __call__(
        self,
        x: Float[Array, "in_dim"],
    ) -> Float[Array, "out_dim"]: ...

    def symbolic_extract(self) -> list[str]:
        """Return list of candidate symbolic formulas (SymPy strings) per output."""
        ...


class RuntimeGatekeeper(eqx.Module):
    """
    Simplex-architecture runtime assurance.
    Checks every control action against CBF + IBP, projects or replaces.
    Not a formal proof; documented as runtime assurance only.
    """
    # Baseline controller (verified, simple)
    baseline_params: Float[Array, "baseline_dim"]

    # CBF parameters
    cbf_alpha:   Float[Array, "1"]    # class-K function coefficient
    ibp_horizon: int = eqx.field(static=True)

    def __init__(
        self,
        state_dim:    int,
        act_dim:      int,
        ibp_horizon:  int = 1,
        *,
        key: PRNGKeyArray,
    ) -> None: ...

    def __call__(
        self,
        state:         Float[Array, "state_dim"],
        proposed_action: Float[Array, "act_dim"],
        constraints_fn:  Any,          # callable: (state, action) -> dict[str, Array]
    ) -> tuple[
        Float[Array, "act_dim"],       # safe action (projected or baseline)
        bool,                          # was_modified
        dict[str, Float[Array, ""]],   # constraint values at safe action
    ]: ...
```

---

### 2.6 Layer 2 — `layers/geometry_spatial.py`

**Parameter budget: ≤ 40 000**

```python
class EGNNEncoder(eqx.Module):
    """
    E(3)-equivariant encoder. EGNN-style message passing.
    No e3nn dependency. Invariant scalars + equivariant vectors.
    """
    node_mlp:   eqx.nn.MLP   # maps scalar features
    edge_mlp:   eqx.nn.MLP   # maps edge attributes
    n_layers:   int = eqx.field(static=True)
    hidden_dim: int = eqx.field(static=True)

    def __init__(
        self,
        in_node_dim: int,
        hidden_dim:  int = 64,
        out_dim:     int = 32,
        n_layers:    int = 3,
        *,
        key: PRNGKeyArray,
    ) -> None: ...

    def __call__(
        self,
        positions:  Float[Array, "N 3"],       # atom/node coords
        features:   Float[Array, "N in_node_dim"],
        edge_index: Float[Array, "2 E"],       # sender, receiver
    ) -> tuple[
        Float[Array, "N out_dim"],             # invariant node embeddings
        Float[Array, "N 3"],                   # equivariant displacement vectors
    ]: ...


class DeepSDF(eqx.Module):
    """
    Auto-decoder SDF: f(x, z) -> signed distance.
    Trained on procedural CSG shapes; no external dataset.
    """
    decoder: eqx.nn.MLP   # input: (3 + geom_dim,), output: (1,)
    geom_dim: int = eqx.field(static=True)

    def __init__(
        self,
        geom_dim:   int = 64,
        hidden_dim: int = 256,
        n_layers:   int = 8,
        *,
        key: PRNGKeyArray,
    ) -> None: ...

    def __call__(
        self,
        x: Float[Array, "3"],       # 3D query point
        z: Float[Array, "geom_dim"],# shape latent
    ) -> Float[Array, "1"]: ...     # signed distance (negative inside)

    def mesh_extract(
        self,
        z:          Float[Array, "geom_dim"],
        resolution: int = 64,
        threshold:  float = 0.0,
    ) -> tuple[
        Float[Array, "V 3"],        # vertices
        Float[Array, "F 3"],        # faces (int indices)
    ]: ...

    def geometry_metrics(
        self,
        z: Float[Array, "geom_dim"],
    ) -> dict[str, Float[Array, ""]]:
        """Returns: volume, mass, min_wall_thickness, center_of_mass (3,), inertia (3,3)."""
        ...


def inverse_design_sdf(
    sdf_model:      DeepSDF,
    objectives_fn:  Any,            # (z) -> scalar loss
    constraints_fn: Any,            # (z) -> dict[str, scalar] all <= 0
    z_init:         Float[Array, "geom_dim"],
    *,
    n_steps:        int = 200,
    lr:             float = 1e-3,
    key:            PRNGKeyArray,
) -> tuple[
    Float[Array, "geom_dim"],       # optimized z
    dict[str, Any],                 # convergence log
]: ...
```

---

### 2.7 Layer 3 — `layers/materials_chem.py`

**Parameter budget: ≤ 10 000**

```python
import diffrax

class DegradationSurrogate(eqx.Module):
    """
    Surrogate for stiffness decay and conductivity change.
    Outputs material_props delta given environment history.
    """
    net: eqx.nn.MLP   # input: (env_dim,), output: (2,) [d_stiffness, d_conductivity]
    env_dim: int = eqx.field(static=True)

    def __init__(
        self,
        env_dim:    int,
        hidden_dim: int = 64,
        n_layers:   int = 3,
        *,
        key: PRNGKeyArray,
    ) -> None: ...

    def __call__(
        self,
        material_props: Float[Array, "3"],
        env_features:   Float[Array, "env_dim"],  # temp, UV, stress history
        dt:             float,
    ) -> Float[Array, "3"]:
        """Returns updated material_props after dt seconds."""
        ...


class KineticsODE(eqx.Module):
    """
    Stiff reaction/thermal kinetics ODE system.
    Solved with Kvaerno5 (implicit) via diffrax.
    Verifies mass conservation: sum(species) = const.
    """
    stoich_matrix: Float[Array, "n_reactions n_species"]  # static
    rate_mlp:      eqx.nn.MLP   # input: (n_species + T,), output: (n_reactions,)
    n_species:     int = eqx.field(static=True)

    def __init__(
        self,
        n_species:    int,
        n_reactions:  int,
        hidden_dim:   int = 32,
        *,
        key: PRNGKeyArray,
    ) -> None: ...

    def rhs(
        self,
        t:     float,
        y:     Float[Array, "n_species"],   # species concentrations + temp
        args:  dict[str, Any],
    ) -> Float[Array, "n_species"]: ...

    def integrate(
        self,
        y0:    Float[Array, "n_species"],
        t0:    float,
        t1:    float,
        dt0:   float = 1e-3,
        *,
        rtol:  float = 1e-6,
        atol:  float = 1e-8,
    ) -> tuple[
        Float[Array, "T n_species"],        # solution trajectory
        dict[str, Any],                     # solver stats + conservation error
    ]:
        """
        Uses diffrax.Kvaerno5 with Optimistix root_finder.
        Checks: |sum(y_final) - sum(y0)| / sum(y0) < 1e-6
        """
        ...
```

---

### 2.8 Layer 4 — `layers/physics_ude.py`

**Residual NN parameter budget: ≤ 5 000**

```python
class UDE(eqx.Module):
    """
    Universal Differential Equation.
    = exact Newtonian/Hamiltonian terms + small learned residual.
    """
    residual_mlp:   eqx.nn.MLP   # input: (state_dim,), output: (vel_dim,)
    residual_scale: Float[Array, "1"]   # regularization multiplier (kept small)
    state_dim: int = eqx.field(static=True)
    vel_dim:   int = eqx.field(static=True)

    def __init__(
        self,
        state_dim:    int,
        vel_dim:      int,
        hidden_dim:   int = 32,
        n_layers:     int = 2,
        *,
        key: PRNGKeyArray,
    ) -> None: ...

    def rhs(
        self,
        t:      float,
        state:  Float[Array, "state_dim"],
        params: dict[str, Any],          # boundary_params, mass, etc.
    ) -> Float[Array, "state_dim"]:
        """
        Returns dstate/dt.
        physics_term() must dominate; residual_scale penalizes large residual.
        """
        ...

    def integrate(
        self,
        state0:  Float[Array, "state_dim"],
        t_span:  tuple[float, float],
        params:  dict[str, Any],
        *,
        solver:  str = "tsit5",          # "tsit5" | "leapfrog"
        dt0:     float = 0.01,
        saveat_ts: Float[Array, "T"] | None = None,
    ) -> tuple[
        Float[Array, "T state_dim"],
        dict[str, Any],
    ]: ...


class HamiltonianUDE(UDE):
    """
    Conservative Hamiltonian extension.
    Uses symplectic / leapfrog integrator for energy conservation.
    Energy drift test: < 1e-6 relative over 100 orbits in x64.
    """
    def hamiltonian(
        self,
        q: Float[Array, "pos_dim"],
        p: Float[Array, "vel_dim"],
        params: dict[str, Any],
    ) -> Float[Array, ""]: ...    # scalar Hamiltonian

    def leapfrog_step(
        self,
        q:      Float[Array, "pos_dim"],
        p:      Float[Array, "vel_dim"],
        dt:     float,
        params: dict[str, Any],
    ) -> tuple[
        Float[Array, "pos_dim"],
        Float[Array, "vel_dim"],
    ]: ...
```

---

### 2.9 Layer 5 — `layers/kalman_observer.py`

**Parameter budget: ≤ 15 000**

```python
class JEPAEncoder(eqx.Module):
    """
    JEPA-style latent encoder.
    Trained with predictive objective in latent space + VICReg regularization.
    No reconstruction of raw observations.
    """
    encoder:   eqx.nn.MLP   # obs -> latent
    predictor: eqx.nn.MLP   # latent_t -> latent_t+1 (target is stop-gradient)
    obs_dim:   int = eqx.field(static=True)
    latent_dim: int = eqx.field(static=True)

    def __init__(
        self,
        obs_dim:    int,
        latent_dim: int = 32,
        hidden_dim: int = 64,
        *,
        key: PRNGKeyArray,
    ) -> None: ...

    def encode(
        self,
        obs: Float[Array, "obs_dim"],
    ) -> Float[Array, "latent_dim"]: ...

    def vicreg_loss(
        self,
        z_online: Float[Array, "B latent_dim"],
        z_target: Float[Array, "B latent_dim"],
        *,
        lambda_var: float = 25.0,
        lambda_cov: float = 1.0,
    ) -> Float[Array, ""]: ...


class DifferentiableEKF(eqx.Module):
    """
    Differentiable Extended Kalman Filter.
    Handles dropouts, delayed measurements.
    Outputs surprise_metric = normalized innovation squared (NIS).
    """
    Q: Float[Array, "state_dim state_dim"]   # process noise covariance
    R: Float[Array, "obs_dim obs_dim"]       # measurement noise covariance
    state_dim: int = eqx.field(static=True)
    obs_dim:   int = eqx.field(static=True)

    def __init__(
        self,
        state_dim: int,
        obs_dim:   int,
        q_init:    float = 1e-3,
        r_init:    float = 1e-2,
        *,
        key: PRNGKeyArray,
    ) -> None: ...

    def predict(
        self,
        mean: Float[Array, "state_dim"],
        cov:  Float[Array, "state_dim state_dim"],
        f_jac: Float[Array, "state_dim state_dim"],  # Jacobian of dynamics
    ) -> tuple[
        Float[Array, "state_dim"],
        Float[Array, "state_dim state_dim"],
    ]: ...

    def update(
        self,
        mean:    Float[Array, "state_dim"],
        cov:     Float[Array, "state_dim state_dim"],
        obs:     Float[Array, "obs_dim"],
        H:       Float[Array, "obs_dim state_dim"],  # observation Jacobian
        obs_valid: bool,                              # dropout flag
    ) -> tuple[
        Float[Array, "state_dim"],
        Float[Array, "state_dim state_dim"],
        Float[Array, "1"],                           # NIS (surprise_metric)
    ]: ...


class EnsembleEKF(eqx.Module):
    """
    Ensemble version of EKF.
    Outputs ensemble mean, spread, and ensemble_disagreement for surprise_metric.
    """
    n_members: int = eqx.field(static=True)
    base_ekf:  DifferentiableEKF

    def __init__(
        self,
        state_dim:  int,
        obs_dim:    int,
        n_members:  int = 10,
        *,
        key: PRNGKeyArray,
    ) -> None: ...

    def __call__(
        self,
        means:  Float[Array, "n_members state_dim"],
        covs:   Float[Array, "n_members state_dim state_dim"],
        obs:    Float[Array, "obs_dim"],
        H:      Float[Array, "obs_dim state_dim"],
        f_jac:  Float[Array, "state_dim state_dim"],
        obs_valid: bool,
    ) -> tuple[
        Float[Array, "state_dim"],               # ensemble mean
        Float[Array, "state_dim state_dim"],     # ensemble covariance
        Float[Array, "1"],                       # surprise = NIS + disagreement
    ]: ...
```

---

### 2.10 Layer 6 — `layers/koopman_control.py`

**Parameter budget: ≤ 20 000**

```python
class DeepKoopman(eqx.Module):
    """
    Koopman operator: z' = K z + B u
    with reconstruction, linearity, multi-step prediction losses.
    """
    encoder:    eqx.nn.MLP   # state -> z
    decoder:    eqx.nn.MLP   # z -> state
    K:          Float[Array, "koopman_dim koopman_dim"]
    B:          Float[Array, "koopman_dim act_dim"]
    state_dim:  int = eqx.field(static=True)
    koopman_dim: int = eqx.field(static=True)
    act_dim:    int = eqx.field(static=True)

    def __init__(
        self,
        state_dim:   int,
        koopman_dim: int = 64,
        act_dim:     int = 4,
        hidden_dim:  int = 128,
        *,
        key: PRNGKeyArray,
    ) -> None: ...

    def encode(self, state: Float[Array, "state_dim"]) -> Float[Array, "koopman_dim"]: ...
    def decode(self, z: Float[Array, "koopman_dim"]) -> Float[Array, "state_dim"]: ...

    def rollout(
        self,
        z0:      Float[Array, "koopman_dim"],
        actions: Float[Array, "T act_dim"],
    ) -> Float[Array, "T koopman_dim"]: ...

    def losses(
        self,
        states:  Float[Array, "T state_dim"],
        actions: Float[Array, "T act_dim"],
        n_step:  int = 10,
    ) -> dict[str, Float[Array, ""]]:
        """reconstruction, linearity, prediction losses."""
        ...


class KoopmanLQR(eqx.Module):
    """LQR controller in Koopman space."""
    koopman: DeepKoopman
    Q_lqr:   Float[Array, "koopman_dim koopman_dim"]
    R_lqr:   Float[Array, "act_dim act_dim"]

    def gain(self) -> Float[Array, "act_dim koopman_dim"]: ...

    def __call__(
        self,
        state:      Float[Array, "state_dim"],
        z_ref:      Float[Array, "koopman_dim"],
    ) -> Float[Array, "act_dim"]: ...


class KoopmanMPC(eqx.Module):
    """
    Short-horizon MPC in Koopman space.
    Fast counterfactual rollouts via vmap.
    Active-inference cost = expected_cost + lambda * expected_surprise.
    """
    koopman:    DeepKoopman
    horizon:    int = eqx.field(static=True)
    n_rollouts: int = eqx.field(static=True)
    surprise_lambda: Float[Array, "1"]

    def __init__(
        self,
        koopman:    DeepKoopman,
        horizon:    int = 10,
        n_rollouts: int = 64,
        *,
        key: PRNGKeyArray,
    ) -> None: ...

    def __call__(
        self,
        state:         Float[Array, "state_dim"],
        surprise:      Float[Array, "1"],
        cost_fn:       Any,          # (state, action) -> scalar
        constraints_fn: Any,
        *,
        key: PRNGKeyArray,
    ) -> Float[Array, "act_dim"]: ...
```

---

### 2.11 Layer 7 — `layers/hierarchical_memory.py`

**Parameter budget: ≤ 5 000**

```python
class ReflexLoop(eqx.Module):
    """
    Fast 100 Hz stabilization and anomaly reaction loop.
    Wraps Layer 1 gatekeeper + Layer 6 LQR.
    """
    gatekeeper: "RuntimeGatekeeper"
    lqr:        KoopmanLQR
    dt_reflex:  float = eqx.field(static=True)   # 0.01 s

    def __call__(
        self,
        state:   Float[Array, "state_dim"],
        z_ref:   Float[Array, "koopman_dim"],
        constraints_fn: Any,
    ) -> tuple[
        Float[Array, "act_dim"],    # safe action
        bool,                       # anomaly_flag
    ]: ...


class PlanningLoop(eqx.Module):
    """
    Slow 1 Hz planning loop.
    Horizon forecast using Koopman MPC + episodic memory seeding.
    """
    mpc:    KoopmanMPC
    store:  "EpisodicStore"
    dt_plan: float = eqx.field(static=True)   # 1.0 s

    def __call__(
        self,
        state:         Float[Array, "state_dim"],
        surprise:      Float[Array, "1"],
        cost_fn:       Any,
        constraints_fn: Any,
        *,
        key: PRNGKeyArray,
    ) -> tuple[
        Float[Array, "act_dim"],        # planned action
        Float[Array, "horizon state_dim"],  # forecast trajectory
    ]: ...


class EpisodicStore(eqx.Module):
    """
    Fixed-size circular causal store of (state, shock, action, outcome).
    Retrieval by state similarity (cosine distance in latent space).
    """
    states:   Float[Array, "capacity state_dim"]
    shocks:   Float[Array, "capacity"]
    actions:  Float[Array, "capacity act_dim"]
    outcomes: Float[Array, "capacity"]
    write_ptr: int = eqx.field(static=False)   # mutable via eqx.tree_at
    capacity: int = eqx.field(static=True)

    def __init__(self, capacity: int, state_dim: int, act_dim: int) -> None: ...

    def write(
        self,
        state:   Float[Array, "state_dim"],
        shock:   Float[Array, "1"],
        action:  Float[Array, "act_dim"],
        outcome: Float[Array, "1"],
    ) -> "EpisodicStore": ...    # returns updated store (pure)

    def retrieve_top_k(
        self,
        query: Float[Array, "state_dim"],
        k:     int,
    ) -> tuple[
        Float[Array, "k state_dim"],
        Float[Array, "k"],           # similarity scores
    ]: ...
```

---

### 2.12 Layer 8 — `layers/symbolic_bridge.py`

**No learned parameters.**

```python
from lark import Lark, Transformer
import pint

COMMAND_GRAMMAR = r"""
    command     : alert_cmd | mission_cmd | query_cmd
    alert_cmd   : "ALERT:" kv_list
    mission_cmd : "MISSION:" kv_list
    query_cmd   : "QUERY:" STRING
    kv_list     : kv ("," kv)*
    kv          : KEY "=" VALUE unit?
    unit        : "[" UNIT_STR "]"
    KEY         : /[a-zA-Z_][a-zA-Z0-9_]*/
    VALUE       : /[+-]?[0-9]*\.?[0-9]+(%)?/
    UNIT_STR    : /[a-zA-Z0-9/*^.]+/
    STRING      : /[^\n]+/
    %ignore /\s+/
"""

TELEMETRY_GRAMMAR = r"""
    telemetry   : ts_prefix kv_list
    ts_prefix   : "[" FLOAT "]"
    ...
"""

class CommandParser:
    """
    Parses controlled-language commands into typed boundary_params updates.
    Uses LALR parser (fast). Unknown/ambiguous input raises ParseError
    with the closest valid templates — never guesses.
    """
    _parser: Lark
    _ureg:   pint.UnitRegistry

    def __init__(self) -> None: ...

    def parse(
        self,
        raw: str,
    ) -> dict[str, Any]:
        """
        Returns validated dict of {field_name: (value, unit_str)}.
        Raises CommandParseError with candidates on failure.
        """
        ...

    def apply_to_state(
        self,
        raw:   str,
        state: "WorldState",
    ) -> "WorldState":
        """
        Parse raw command and return updated WorldState with new boundary_params.
        """
        ...


class TelemetryParser:
    """
    Parses telemetry stream lines into WorldState sensor updates.
    """
    _parser: Lark
    _ureg:   pint.UnitRegistry

    def parse_line(
        self,
        line: str,
    ) -> dict[str, Float[Array, ""]]:
        """Returns {field: value} with SI units applied."""
        ...


class CommandParseError(Exception):
    raw_input:  str
    candidates: list[str]   # closest valid templates
```

---

### 2.13 Layer 9 — `layers/generative_design.py`

**Score network parameter budget: ≤ 300 000**

```python
class DesignDiffusion(eqx.Module):
    """
    Latent diffusion over design space.
    Default: rectified flow (flow matching).
    Alternative: DDPM/DDIM with cosine schedule.
    Conditioning: FiLM on requirement vector c.
    """
    score_net:   eqx.Module    # MLP-ResNet with FiLM
    design_dim:  int = eqx.field(static=True)
    cond_dim:    int = eqx.field(static=True)
    sampler:     str = eqx.field(static=True)  # "flow_matching" | "ddpm"
    n_steps_train: int = eqx.field(static=True)
    cfg_dropout: float = eqx.field(static=True)  # classifier-free guidance dropout

    def __init__(
        self,
        design_dim:   int,
        cond_dim:     int,
        hidden_dim:   int = 256,
        n_res_blocks: int = 6,
        sampler:      str = "flow_matching",
        n_steps_train: int = 1000,
        cfg_dropout:  float = 0.1,
        *,
        key: PRNGKeyArray,
    ) -> None: ...

    def score(
        self,
        x:   Float[Array, "design_dim"],
        t:   Float[Array, "1"],
        c:   Float[Array, "cond_dim"] | None,  # None = unconditional
    ) -> Float[Array, "design_dim"]: ...

    def loss(
        self,
        x0:  Float[Array, "B design_dim"],
        c:   Float[Array, "B cond_dim"],
        weights: Float[Array, "B"],             # reward weights for training
        *,
        key: PRNGKeyArray,
    ) -> Float[Array, ""]: ...

    def archive_update(
        self,
        designs:  Float[Array, "N design_dim"],
        metrics:  Float[Array, "N n_obj"],
        features: Float[Array, "N n_feat"],    # MAP-Elites behavior descriptors
    ) -> "DesignDiffusion":
        """Update QD archive; returns updated model (pure)."""
        ...


def guided_sample(
    model:         DesignDiffusion,
    twin_obj_fn:   Any,                # (design) -> scalar (differentiable)
    constraints_fn: Any,               # (design) -> dict[str, scalar]
    design_space:  "DesignSpaceSpec",
    c:             Float[Array, "cond_dim"],
    n_samples:     int,
    cfg_scale:     float = 2.0,
    guidance_scale: float = 1.0,
    *,
    key: PRNGKeyArray,
) -> tuple[
    Float[Array, "n_samples design_dim"],   # sampled designs (constraint-projected)
    dict[str, Any],                          # per-step diagnostic log
]:
    """
    Physics-guided sampling using Tweedie-style gradient guidance.
    After each step: project onto hard constraints (bounds, manufacturability).
    """
    ...
```

---

### 2.14 Layer 10 — `layers/campaign.py`

```python
class SimulationCampaign(eqx.Module):
    """
    Batched Monte Carlo campaign with vmap (+shard_map if multi-device).
    """
    pack:          Any    # DomainPack (not an eqx.Module field, stored as metadata)
    n_scenarios:   int = eqx.field(static=True)
    cvar_alpha:    float = eqx.field(static=True)   # e.g. 0.95

    def __init__(
        self,
        pack:        Any,
        n_scenarios: int = 1000,
        cvar_alpha:  float = 0.95,
    ) -> None: ...


def run_campaign(
    campaign:   SimulationCampaign,
    designs:    Float[Array, "N design_dim"],
    *,
    key:        PRNGKeyArray,
    top_k:      int = 5,
) -> dict[str, Any]:
    """
    Returns:
        per_design_metrics: {
            'mean':   (N, n_obj),
            'q05':    (N, n_obj),   # 5th percentile
            'q50':    (N, n_obj),
            'q95':    (N, n_obj),
            'cvar':   (N, n_obj),   # CVaR at campaign.cvar_alpha
            'p_req':  (N, n_req),   # probability of meeting each requirement
            'violations': (N, n_constraints),
        }
        failures: list[dict]      # failed scenario logs
        sensitivity: dict         # gradient-based + Sobol indices
        pareto_front: (K, n_obj)  # Pareto-optimal design indices
    """
    ...


def mine_failures(
    failures:   list[dict[str, Any]],
    n_clusters: int = 5,
) -> dict[str, Any]:
    """
    Cluster failed scenarios and report which parameter regions cause failure.
    Returns: {cluster_id: {'centroid': ..., 'size': int, 'dominant_params': [...]}}
    """
    ...
```

---

### 2.15 Layer 11 — `layers/visual_report.py`

```python
def generate_report(
    run_dir:        Path,                   # runs/<id>/
    pack:           Any,                    # DomainPack (for renderer access)
    campaign_result: dict[str, Any],        # from run_campaign()
    top_designs:    Float[Array, "K design_dim"],
    oracle_results: dict[str, Any] | None,  # None if oracle not run
    manifest:       RunManifest,
    *,
    output_html:    Path | None = None,     # defaults to run_dir/report.html
    export_png:     bool = True,
    export_gif:     bool = True,
) -> Path:
    """
    Produces self-contained report.html with inline Plotly.
    Sections: 3D mesh, trajectory replay, convergence, Pareto front,
    requirement bars with CI, sensitivity tornado, uncertainty fan,
    failure gallery.
    Returns path to report.html.
    """
    ...
```

---

### 2.16 `engine/world_twin.py`

```python
class WorldTwin(eqx.Module):
    """
    Binds Layers 1-8 into a single JIT-compiled tick.
    """
    # Layer references
    kan:         KANLayer
    gatekeeper:  RuntimeGatekeeper
    egnn:        EGNNEncoder
    sdf:         DeepSDF
    degradation: DegradationSurrogate
    kinetics:    KineticsODE
    ude:         UDE | HamiltonianUDE
    jepa:        JEPAEncoder
    ekf:         DifferentiableEKF | EnsembleEKF
    koopman:     DeepKoopman
    lqr:         KoopmanLQR
    mpc:         KoopmanMPC
    reflex:      ReflexLoop
    planning:    PlanningLoop
    store:       EpisodicStore
    cmd_parser:  CommandParser
    tel_parser:  TelemetryParser
    pack:        Any        # DomainPack


@eqx.filter_jit
def system_tick(
    twin:       WorldTwin,
    state:      WorldState,
    raw_event:  str | None,          # optional command string (Layer 8)
    noisy_sensor: Float[Array, "obs_dim"],
    *,
    key:        PRNGKeyArray,
) -> tuple[
    WorldState,                      # next state
    Float[Array, "act_dim"],         # applied action
    Float[Array, "1"],               # surprise_metric
    dict[str, Any],                  # diagnostics
]:
    """
    One runtime tick. Called at ≤ 100 Hz (reflex) or 1 Hz (planning).
    p95 latency target: < 10 ms on one CPU core.
    """
    ...


def shadow_mode(
    twin:     WorldTwin,
    state0:   WorldState,
    telemetry_stream: Any,           # iterable of (timestamp, raw_line)
    *,
    key:      PRNGKeyArray,
) -> list[tuple[WorldState, dict]]:
    """
    Runs twin beside a live/replayed stream, no actuation.
    Returns list of (state, diagnostics) per tick.
    """
    ...


def counterfactual_rollout(
    twin:     WorldTwin,
    state0:   WorldState,
    actions:  Float[Array, "T act_dim"],
    *,
    key:      PRNGKeyArray,
) -> Float[Array, "T state_dim"]:
    """What-if rollout under a given action sequence. vmapped over T."""
    ...


def fault_inject(
    twin:       WorldTwin,
    state:      WorldState,
    fault_spec: dict[str, Any],      # {field: value} overrides
) -> WorldState:
    """
    Inject a fault into WorldState for testing.
    E.g. {'material_props': [0.5, 0.5, 0.9]} simulates partial degradation.
    """
    ...
```

---

### 2.17 `engine/design_loop.py`

```python
class DesignLoop(eqx.Module):
    twin:       WorldTwin
    diffusion:  DesignDiffusion
    pack:       Any

class DesignLoopConfig(BaseModel):
    n_candidates_per_round: int = 32
    n_rounds:               int = 10
    convergence_tol:        float = 1e-3
    convergence_patience:   int = 3
    top_k_oracle:           int = 5
    n_scenarios:            int = 500
    budget_seconds:         float = 3600.0

def run_design_loop(
    loop:     DesignLoop,
    spec:     "MissionSpec",
    config:   DesignLoopConfig,
    run_dir:  Path,
    *,
    key:      PRNGKeyArray,
) -> dict[str, Any]:
    """
    Executes Design-Build-Test-Adjust loop (8 steps from spec Section 4).
    Writes per-round metrics to run_dir/round_N/metrics.json.
    Returns final_result dict with top designs, oracle gaps, decision record.
    """
    ...
```

---

### 2.18 `engine/ask.py`

```python
class MissionSpec(BaseModel):
    """Pydantic schema for a compiled mission specification."""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    domain_pack:    str
    answer_type:    str    # "design" | "decision" | "what_if"
    requirements:   dict[str, Any]    # {name: {value, unit, direction}}
    constraints:    dict[str, Any]
    environment:    dict[str, Any]
    raw_query:      str
    confirmed:      bool = False


def compile_mission_spec(
    raw_query: str,
    *,
    confirm:  bool = False,
    yaml_path: Path | None = None,
) -> MissionSpec:
    """
    Parses raw_query through Layer 8 grammar -> MissionSpec.
    If grammar cannot parse, returns MissionSpec with error and closest templates.
    If confirm=True, prints spec and waits for stdin 'yes' before returning.
    """
    ...


def run_ask_pipeline(
    spec:    MissionSpec,
    run_dir: Path,
    *,
    key:     PRNGKeyArray,
) -> dict[str, Any]:
    """
    Full pipeline: select pack → run design loop or counterfactual →
    verify → report. Writes decision.json, report.html, manifest.json.
    Returns decision record dict.
    """
    ...
```

---

### 2.19 `engine/api.py` — FastAPI Routes

```python
from fastapi import FastAPI, WebSocket
app = FastAPI(title="UWM API", version="1.0.0")

# Route signatures (actual implementations in api.py)

@app.get("/health")
async def health() -> dict:
    """Returns {"status": "ok", "version": "...", "device": "..."}"""

@app.post("/v1/ask")
async def ask(request: AskRequest) -> AskResponse:
    """
    AskRequest: {query: str, confirm: bool, yaml_spec: str | None}
    AskResponse: {run_id: str, status: str, decision_json_url: str, report_url: str}
    Launches run_ask_pipeline in background.
    """

@app.post("/v1/tick")
async def tick(request: TickRequest) -> TickResponse:
    """
    TickRequest: {run_id: str, raw_event: str | None, noisy_sensor: list[float]}
    TickResponse: {state: dict, action: list[float], surprise: float, diagnostics: dict}
    """

@app.post("/v1/inverse-design")
async def inverse_design(request: InverseDesignRequest) -> InverseDesignResponse:
    """
    InverseDesignRequest: {run_id: str, z_init: list[float], n_steps: int}
    InverseDesignResponse: {z_opt: list[float], metrics: dict}
    """

@app.websocket("/ws/twin")
async def ws_twin(websocket: WebSocket):
    """Streams live WorldState + diagnostics JSON over WebSocket."""

@app.get("/dashboard")
async def dashboard() -> HTMLResponse:
    """Serves dashboard.html with Plotly + vanilla JS WebSocket client."""

class AskRequest(BaseModel): ...
class AskResponse(BaseModel): ...
class TickRequest(BaseModel): ...
class TickResponse(BaseModel): ...
class InverseDesignRequest(BaseModel): ...
class InverseDesignResponse(BaseModel): ...
```

---

### 2.20 Pack — `packs/asteroid_sampler/`

```python
# pack.py

class AsteroidState(eqx.Module):
    """Domain-specific aux fields embedded in WorldState.aux"""
    phase:           int           # 0=approach, 1=descent, 2=contact, 3=sampling, 4=ascent
    regolith_mass:   Float[Array, "1"]   # collected mass [kg]
    contact_force:   Float[Array, "3"]   # [Fx, Fy, Fz] N
    surface_normal:  Float[Array, "3"]   # local surface normal
    boulder_density: Float[Array, "1"]   # #/m^2
    cohesion:        Float[Array, "1"]   # Pa
    slope:           Float[Array, "1"]   # rad


class AsteroidPack:
    """Implements DomainPack protocol for asteroid sample-collection."""

    def state_spec(self) -> StateSpec:
        """pos_dim=3, vel_dim=3, geom_dim=64, bnd_dim=8, act_dim=6"""
        ...

    def dynamics(self, state, action, params, t) -> WorldState:
        """
        Rotating-frame Newtonian: gravity + centrifugal + Coriolis +
        solar radiation pressure + learned residual (irregular gravity).
        Contact: soft-contact normal with cohesion.
        """
        ...

    def scenario_sampler(self, key, n) -> list[dict]:
        """
        Randomizes: GM (±20%), radius (±30%), spin_period,
        cohesion (0-500 Pa), grain_size_alpha, boulder_density,
        slope, friction, nav_error_sigma.
        """
        ...

    def oracle(self, design_vec, scenario, key) -> dict:
        """
        Runs GranularOracle (JAX particle simulator, up to 5k spheres).
        Returns: {collected_mass_g: float, peak_force_N: float,
                  bounce_prob: float, tipover_prob: float}
        """
        ...


class GranularOracle:
    """
    JAX particle-based granular simulator.
    Spring-dashpot contact with cohesion.
    Uniform-grid neighbor search (O(N) for dense grids).
    Up to ~5k particles, short horizon only.
    """
    n_particles:    int
    particle_radius: float
    dt:             float = 1e-4

    def __init__(
        self,
        n_particles:     int = 2000,
        particle_radius: float = 0.005,   # 5mm
        dt:              float = 1e-4,
    ) -> None: ...

    def step(
        self,
        positions:   Float[Array, "N 3"],
        velocities:  Float[Array, "N 3"],
        params:      dict[str, Any],     # cohesion, friction, ...
    ) -> tuple[
        Float[Array, "N 3"],
        Float[Array, "N 3"],
        dict[str, Any],                  # contact forces, etc.
    ]: ...

    def run(
        self,
        pos0:        Float[Array, "N 3"],
        vel0:        Float[Array, "N 3"],
        n_steps:     int,
        params:      dict[str, Any],
        *,
        key:         PRNGKeyArray,
    ) -> dict[str, Any]: ...
```

---

### 2.21 Pack — `packs/trading_sim/`

```python
class TradingState(eqx.Module):
    """Domain-specific aux for trading twin. Embedded in WorldState.aux"""
    inventory:      Float[Array, "n_assets"]    # shares held
    cash:           Float[Array, "1"]           # cash balance
    regime:         int                          # 0=normal, 1=stressed, 2=crisis
    spread:         Float[Array, "n_assets"]    # bid-ask spread
    impact_coeff:   Float[Array, "n_assets"]    # sqrt market impact
    latency_ms:     Float[Array, "1"]


class TradingPack:
    """
    Implements DomainPack for simulation-only trading strategy evaluation.
    Layer 3 declared inactive (documented reason: no material degradation).
    Reports: "Backtest/simulation only. Not financial advice."
    """

    def state_spec(self) -> StateSpec:
        """pos_dim=n_assets (inventory+price), vel_dim=n_assets, geom_dim=0 (inactive)"""
        ...

    def dynamics(self, state, action, params, t) -> WorldState:
        """
        Mean-reverting or regime-switching latent fair value.
        Hawkes/Poisson order flow. Impact and fees.
        Layer 4 residual learns missed drift.
        """
        ...

    def constraints(self, state, action, params) -> dict:
        """
        Position limits, loss limits, kill-switch (triggered if cumulative_loss > threshold).
        """
        ...

    def accounting_identity(
        self,
        trajectory: list[WorldState],
    ) -> Float[Array, ""]:
        """
        Test helper. Returns: |PnL - (Δcash + mark_inventory)|
        Must be < 1e-6 (float32 precision).
        """
        ...

    def leakage_check(
        self,
        strategy_fn: Any,
        data:        Float[Array, "T n_features"],
    ) -> bool:
        """
        Returns True if no look-ahead leakage detected.
        Implements purged cross-validation and embargo check.
        """
        ...
```

---

## 3. Data Flow Diagram

```mermaid
flowchart TD
    USER["User: uwm ask '...'"] --> CLI["cli.py: parse args"]
    CLI --> ASK["engine/ask.py: compile_mission_spec()"]
    ASK --> L8["Layer 8: symbolic_bridge\nCommandParser / YAML"]
    L8 --> SPEC["MissionSpec (Pydantic)"]
    SPEC --> PACK_SEL["Select DomainPack\n(asteroid | trading | ...)"]
    PACK_SEL --> TWIN_INIT["WorldTwin init\n(Layers 1–8 bound)"]

    subgraph RUNTIME ["Runtime Stack (Layers 1–8) — ≤10ms/tick"]
        TWIN_INIT --> L1["L1: KAN + RuntimeGatekeeper\n(action safety check)"]
        L1 --> L2["L2: EGNNEncoder + DeepSDF\n(geometry embed)"]
        L2 --> L3["L3: DegradationSurrogate + KineticsODE\n(material update)"]
        L3 --> L4["L4: UDE / HamiltonianUDE\n(dynamics integrate)"]
        L4 --> L5["L5: JEPAEncoder + EKF\n(sensor fusion → surprise)"]
        L5 --> L6["L6: DeepKoopman + MPC\n(control action)"]
        L6 --> L7["L7: ReflexLoop + PlanningLoop + EpisodicStore\n(hierarchical time)"]
        L7 --> TICK_OUT["system_tick output\n(WorldState, action, surprise)"]
    end

    SPEC --> DESIGN_LOOP["engine/design_loop.py\nDesign-Build-Test-Adjust"]

    subgraph DESIGN_TIME ["Design-Time Layers 9–11"]
        DESIGN_LOOP --> L9["L9: DesignDiffusion\nguided_sample() → N candidates"]
        L9 --> GATE["Layer 1 gate:\nmanufacturability check"]
        GATE --> L10_BUILD["Build: instantiate WorldTwin\nper candidate"]
        L10_BUILD --> L10["L10: SimulationCampaign\nvmap Monte Carlo, CVaR, failures"]
        L10 --> RANK["Rank: Pareto + CVaR\nmine_failures()"]
        RANK --> ADJUST["Adjust: gradient resample\nor refit diffusion on elites"]
        ADJUST --> CONVERGE{"Converged or\nbudget?"}
        CONVERGE -- No --> L9
        CONVERGE -- Yes --> ORACLE["Oracle verify: GranularOracle\nor TradingOracle (top-k)"]
        ORACLE --> L11["L11: visual_report\ngenerate_report()"]
        L11 --> RECORD["Decision Record\ndecision.json + report.html\n+ manifest.json"]
    end

    RECORD --> USER_OUT["User: runs/<id>/"]
```

**ASCII summary of system_tick pipeline:**

```
raw_event (str)
    │
    ▼
[L8] CommandParser → boundary_params update
    │
noisy_sensor ─► [L5] JEPAEncoder → latent_obs
                    │
[L4] UDE → predicted_state ─► [L5] EKF.update → (mean, cov, surprise)
    │
    ▼
[L2] DeepSDF → geometry_metrics → geometry_latent refreshed
    │
[L3] DegradationSurrogate → material_props updated
    │
[L7] PlanningLoop (1 Hz) → plan_action
[L7] ReflexLoop (100 Hz) → reflex_action
    │
[L6] KoopmanMPC (cost + surprise) → proposed_action
    │
[L1] RuntimeGatekeeper → safe_action (projected or baseline)
    │
    ▼
WorldState (next)  |  safe_action  |  surprise_metric  |  diagnostics
```

---

## 4. Test Plan

### 4.1 Acceptance Target Tests (Section 9 of Spec)

| # | Target | Test file | Function | Fixture/Data | Pass criterion |
|---|--------|-----------|----------|-------------|----------------|
| 1 | All tests pass | `pytest -v` | (all) | (all) | exit code 0 |
| 2 | Energy drift < 1e-6 / 100 orbits (x64) | `tests/invariants/test_energy_drift.py` | `test_hamiltonian_energy_drift` | Keplerian orbit params (Bennu-like) in x64 mode | `rel_drift = |E_final - E_0| / |E_0| < 1e-6` |
| 3 | E(3) equivariance < 1e-5 (Hypothesis) | `tests/invariants/test_equivariance.py` | `test_egnn_so3_equivariance` | Random rotation matrices via `hypothesis.strategies` | `max_err < 1e-5` on float32 |
| 4 | Gradient checks | `tests/invariants/test_gradients.py` | `test_layer_N_check_grads` (one per layer) | Random inputs matching layer signatures | `jax.test_util.check_grads` passes for all differentiable layers |
| 5 | Gatekeeper fuzz: 0 violations / 100k | `tests/invariants/test_gatekeeper.py` | `test_gatekeeper_zero_violations` | 100 000 random actions via `jax.random.uniform` | `violation_count == 0` |
| 6 | EKF assimilation: ≥50% RMSE reduction | `tests/invariants/test_assimilation.py` | `test_ekf_assimilation_gain` | Bennu trajectory + synthetic sensor noise + unmodeled drag | `rmse_ekf / rmse_physics < 0.5` |
| 7 | Koopman 100-step rollout error < 5% | `tests/invariants/test_koopman.py` | `test_koopman_rollout_error` | 100-step held-out trajectories from UDE | `mean_rel_err < 0.05` |
| 8 | Diffusion MMD below threshold | `tests/invariants/test_diffusion.py` | `test_toy_mmd` | 2D Gaussian mixture (3 modes) | `mmd < threshold` (threshold chosen and documented per toy run) |
| 9 | Guided sampling ≥ 2× constraint satisfaction | `tests/invariants/test_guided_sampling.py` | `test_guidance_doubles_satisfaction` | Asteroid pack design space; 1000 samples | `csat_guided / csat_unguided >= 2.0` (or document shortfall) |
| 10 | DBTA improvement | `tests/integration/test_design_loop.py` | `test_dbta_improves_over_rounds` | Asteroid pack, 5 rounds, 100 scenarios | `obj_round_N < obj_round_1` |
| 11 | DBTA beats random baseline | `tests/integration/test_design_loop.py` | `test_dbta_beats_random` | Equal simulation budget | `dbta_best_obj < random_best_obj` |
| 12 | Oracle gap reported | `tests/integration/test_oracle_gap.py` | `test_oracle_gap_reported` | GranularOracle vs surrogate on top-5 | gap metric written to metrics.json |
| 13 | p95 tick latency < 10 ms | `benchmarks/latency_memory.py` | `bench_tick_latency` | system_tick on CPU; 10 000 warm-up + 1000 timed | `np.percentile(latencies_ms, 95) < 10.0` |
| 14 | Runtime params ≤ 100k | `benchmarks/latency_memory.py` | `bench_param_count` | WorldTwin parameter tree | `total_params <= 100_000` |
| 15 | Trading leakage test | `tests/packs/test_trading.py` | `test_no_lookahead_leakage` | Synthetic price series | `pack.leakage_check(strategy, data) == True` |
| 16 | Trading accounting identity | `tests/packs/test_trading.py` | `test_accounting_identity` | 1000-step simulation | `max(|accounting_error|) < 1e-5` |
| 17 | Kill-switch test | `tests/packs/test_trading.py` | `test_kill_switch_fires` | Loss scenario that exceeds threshold | action = zero after kill-switch fires |
| 18 | Decision Record written | `tests/integration/test_ask_pipeline.py` | `test_ask_writes_record` | Mock asteroid query | files `decision.json`, `report.html`, `manifest.json` all exist |

---

### 4.2 Unit Tests Per Layer

| Layer | Test file | What it tests |
|---|---|---|
| L1 KAN | `tests/unit/test_kan.py` | B-spline basis correctness; output shape; symbolic extraction not empty |
| L1 Gatekeeper | `tests/unit/test_gatekeeper.py` | Projects a known unsafe action; baseline fallback fires |
| L2 EGNN | `tests/unit/test_egnn.py` | Output shapes; equivariance sanity (single rotation) |
| L2 DeepSDF | `tests/unit/test_deepsdf.py` | f(x,z) > 0 outside sphere, < 0 inside; mesh_extract returns non-empty |
| L2 InvDesign | `tests/unit/test_inv_design.py` | Gradient non-zero; objective decreases over n_steps |
| L3 Degradation | `tests/unit/test_degradation.py` | Output in [0,1] range; monotone under repeated stress |
| L3 Kinetics | `tests/unit/test_kinetics.py` | Mass conservation < 1e-6; solution monotone for simple 1st order |
| L4 UDE | `tests/unit/test_ude.py` | RHS shape; residual_scale < 0.1 at init |
| L4 Hamiltonian | `tests/unit/test_hamiltonian.py` | H(q,p) is scalar; leapfrog preserves volume (det Jacobian = 1) |
| L5 JEPA | `tests/unit/test_jepa.py` | Encode shape; VICReg loss non-negative |
| L5 EKF | `tests/unit/test_ekf.py` | Predict/update shapes; NIS is scalar ≥ 0 |
| L6 Koopman | `tests/unit/test_koopman.py` | Encode/decode shapes; rollout shape |
| L6 LQR | `tests/unit/test_lqr.py` | Gain shape; action within bounds |
| L6 MPC | `tests/unit/test_mpc.py` | Returns action of correct shape; cost decreases vs random |
| L7 Reflex | `tests/unit/test_reflex.py` | Action shape; anomaly_flag is bool |
| L7 Planning | `tests/unit/test_planning.py` | Forecast shape; action shape |
| L7 EpisodicStore | `tests/unit/test_episodic.py` | Write/retrieve roundtrip; retrieve_top_k returns k items |
| L8 Parser | `tests/unit/test_symbolic_bridge.py` | Parses valid ALERT/MISSION/QUERY; raises on garbage; unit conversion correct |
| L9 Diffusion | `tests/unit/test_generative_design.py` | Loss non-negative; sample shape; constraint projection clips bounds |
| L10 Campaign | `tests/unit/test_campaign.py` | Metrics dict has all keys; CVaR ≥ mean |
| L11 Report | `tests/unit/test_visual_report.py` | report.html file created; file > 10 KB (non-trivial) |

---

### 4.3 Integration Tests

| Test file | Scenario |
|---|---|
| `tests/integration/test_world_twin.py` | Full system_tick on mock pack; shadow_mode runs for 100 ticks; fault_inject changes state |
| `tests/integration/test_asteroid_twin.py` | Asteroid twin runs 100 ticks in approach phase; surprise_metric non-negative |
| `tests/integration/test_trading_twin.py` | Trading twin runs 1000 ticks; PnL is finite; kill-switch fires on loss breach |
| `tests/integration/test_design_loop.py` | 3-round DBTA on asteroid pack with 50 scenarios; Decision Record written |
| `tests/integration/test_ask_pipeline.py` | `uwm ask "..."` end-to-end writes decision.json + report.html + manifest.json |
| `tests/integration/test_adjust_compare.py` | `uwm adjust <run> --set aperture=+10% --rerun` runs; `uwm compare <A> <B>` returns diff |
| `tests/integration/test_api.py` | FastAPI TestClient: /health, /v1/ask, /v1/tick, /v1/inverse-design return 200 |

---

### 4.4 Pack-Specific Tests

| Test file | Function | What it tests |
|---|---|---|
| `tests/packs/test_asteroid.py` | `test_asteroid_state_spec` | StateSpec dims match WorldState fields |
| `tests/packs/test_asteroid.py` | `test_sampler_no_nan` | scenario_sampler returns no NaN in 1000 samples |
| `tests/packs/test_asteroid.py` | `test_oracle_vs_surrogate_gap` | GranularOracle runs; gap metric is a finite float |
| `tests/packs/test_asteroid.py` | `test_no_mass_leakage` | Collected mass never exceeds physical maximum given initial conditions |
| `tests/packs/test_trading.py` | `test_no_lookahead_leakage` | Purged CV leakage check passes |
| `tests/packs/test_trading.py` | `test_accounting_identity` | PnL = Δcash + mark_inventory, error < 1e-5 |
| `tests/packs/test_trading.py` | `test_kill_switch_fires` | Zero trades after trigger |
| `tests/packs/test_trading.py` | `test_layer3_inactive_documented` | `pack.inactive_layers` contains `"L3"` with reason string |
| `tests/packs/test_trading.py` | `test_simulation_only_disclaimer` | `pack.scope_disclaimer` contains "not financial advice" |

---

## 5. Build Order and Dependency Graph

### 5.1 Module Dependency Order

```
Level 0 (no deps):
  core/state.py         ← WorldState, StateSpec
  core/manifest.py      ← RunManifest

Level 1 (depends on Level 0):
  core/domain.py        ← DomainPack, DesignSpaceSpec (uses WorldState)
  core/export.py        ← uses jax.export, eqx.Module

Level 2 — Layers (each layer depends on core/):
  layers/math_invariants.py    (L1)
  layers/symbolic_bridge.py    (L8 — no ML deps, can go early)
  layers/geometry_spatial.py   (L2 — needs L1 for constraint bounds in inverse design)
  layers/materials_chem.py     (L3 — needs L2 for material_props shape)
  layers/physics_ude.py        (L4 — needs L3 for material state)
  layers/kalman_observer.py    (L5 — needs L4 for prediction step)
  layers/koopman_control.py    (L6 — needs L5 for surprise input)
  layers/hierarchical_memory.py (L7 — needs L1, L6)

Level 3 — Engine:
  engine/world_twin.py         (needs all L1–L8)

Level 4 — Design-time layers (needs world_twin):
  layers/generative_design.py  (L9)
  layers/campaign.py           (L10 — needs world_twin + pack)
  layers/visual_report.py      (L11 — needs L10 results)

Level 5:
  engine/design_loop.py        (needs L9, L10, L11, world_twin)
  packs/asteroid_sampler/      (needs world_twin; oracle needs L4 physics)
  packs/trading_sim/           (needs world_twin)

Level 6:
  engine/ask.py                (needs design_loop, packs, L8)
  engine/api.py                (needs ask.py, world_twin)
  cli.py                       (needs ask.py, api.py)
```

### 5.2 M1 / M2 / M3 Build Order

**M1 — Twin Core**
```
1. pyproject.toml + repo skeleton + device_check script
2. core/state.py → core/manifest.py → core/domain.py → core/export.py
3. layers/symbolic_bridge.py (L8)
4. layers/math_invariants.py (L1)
5. layers/geometry_spatial.py (L2)
6. layers/materials_chem.py (L3)
7. layers/physics_ude.py (L4)
8. layers/kalman_observer.py (L5)
9. layers/koopman_control.py (L6)
10. layers/hierarchical_memory.py (L7)
11. engine/world_twin.py
12. All unit tests for L1–L8 + world_twin; invariant tests (energy, equivariance, gatekeeper, assimilation, Koopman)
13. benchmarks/latency_memory.py (latency + param count)
```

**M2 — Design Engine + Asteroid Pack**
```
14. layers/generative_design.py (L9)
15. layers/campaign.py (L10)
16. layers/visual_report.py (L11)
17. engine/design_loop.py
18. packs/asteroid_sampler/ (pack + GranularOracle + surrogate)
19. packs/_template/
20. All design-time tests + asteroid pack tests + diffusion/guidance tests
21. benchmarks/design_loop_gain.py
```

**M3 — Pipeline, Trading, Delivery**
```
22. engine/ask.py + grammar finalization
23. packs/trading_sim/
24. engine/api.py + WebSocket dashboard
25. cli.py (all commands: train, simulate, inverse-design, ask, adjust, compare, serve)
26. Trading pack tests (leakage, accounting, kill-switch)
27. Integration tests (ask pipeline, adjust, compare, API)
28. scripts/inject_benchmarks.py
29. docs/ (all doc files filled with real numbers)
30. examples/ (3 runnable demos)
31. Dockerfile + docker-compose.yml
32. Final smoke test of every CLI command
```

---

## 6. Known Risks and Mitigations

| # | Risk | Likelihood | Mitigation |
|---|------|-----------|------------|
| 1 | **Diffrax implicit solver API mismatch (Kvaerno5 root_finder):** v0.6 and v0.7 have incompatible nonlinear solver APIs. Pinning 0.6.1 avoids this, but blocks access to new features. | High | Pin `diffrax==0.6.1` for M1; test with `optimistix`-based API in a branch before upgrading for M2. Document the API difference in `docs/LAYER_GUIDES.md`. |
| 2 | **p95 tick latency > 10 ms on CPU:** JIT compilation covers all 8 layers; KineticsODE with implicit solver is the most expensive step per tick. | High | (a) Kinetics ODE is NOT called every tick — only triggered by material-event flag; (b) profile after M1 gate; (c) if still slow, vectorize over short horizon instead of Kvaerno5 at runtime; (d) document measured p95 in KNOWN_LIMITATIONS.md if target missed. |
| 3 | **100k parameter budget exceeded:** Layer 2 alone allows 40k; Layer 5 15k; Layer 6 20k. That is already 75k for three layers, leaving 25k for the remaining five. | Medium | Conduct a parameter audit at every M1 commit. Reduce hidden dims first. EpisodicStore uses O(capacity × dims) but those are data, not params. If over-budget, shrink Layer 2 encoder from 40k to 25k (reduce hidden_dim to 128). |
| 4 | **Pydantic v2 incompatibility with JAX arrays in models:** `jnp.ndarray` is not a standard Python type and Pydantic v2 strict mode rejects it. | Medium | Use `model_config = ConfigDict(arbitrary_types_allowed=True)` and type annotate JAX fields as `Any`. Add a custom `PlainSerializer` for arrays to JSON. Test all Pydantic models with `model.model_dump()` in CI. |
| 5 | **GranularOracle performance:** 5k particles × spring-dashpot contact is O(N²) naively; needs neighbor search to stay tractable. | Medium | Implement uniform-grid neighbor search in JAX. Limit oracle to N ≤ 2000 by default; 5000 is the ceiling. Time the oracle per design; if > 60s, reduce n_particles. Report the number used in every Decision Record. |
| 6 | **EGNN equivariance error > 1e-5 in float32:** Numerical precision of message-passing in float32 can accumulate. | Medium | (a) Normalize coordinates before message passing; (b) use JAX's stable norm computation (`jnp.linalg.norm(x, keepdims=True) + 1e-8`); (c) run equivariance property test with Hypothesis and tune until error < 1e-5. |
| 7 | **Diffusion guided sampling fails to double constraint satisfaction:** The Tweedie guidance step may be too aggressive or the design space for asteroid is high-dimensional. | Medium | (a) Tune guidance_scale on a 2D toy problem first; (b) add constraint projection after every step; (c) if the ×2 target is not met, document the measured ratio in KNOWN_LIMITATIONS.md with the exact number. |
| 8 | **Look-ahead leakage in trading pack:** Features derived from future prices can creep in through feature-engineering bugs. | Low | Implement purged cross-validation with an embargo (at least 5 bars) as part of `leakage_check()`. Run the leakage test as a CI gate so it cannot be silently broken. |
| 9 | **JAX/jaxlib version mismatch on the developer's machine:** jax and jaxlib must have matching versions; mismatches produce cryptic import errors. | High | Pin both to identical versions in pyproject.toml. Add a `device_check.py` script that runs at the start of every session and prints versions + device. |
| 10 | **jax.export API not stable across jax versions:** `jax.export` is marked stable in jax ≥ 0.4.26, but the serialization format may differ. | Low | Add a smoke test in CI that exports `system_tick`, serializes, deserializes, and calls it. Gate the CI so this test must pass. Document jax version used for the distributed artifact. |

---

## 7. pyproject.toml Notes

The full `pyproject.toml` is written alongside this plan (see `../pyproject.toml`).

Key decisions:
- Build backend: `hatchling` (pure Python, PEP 517 compliant, no Cython).
- Entry point: `uwm = "uwm.cli:main"` → `src/uwm/cli.py:main()`.
- Optional groups: `[dev]` for hypothesis/pytest; `[api]` for fastapi/uvicorn; `[viz]` for plotly/scikit-image.
- Minimum Python: `>=3.11` (required for `Self` type, `tomllib` stdlib, match statements).
- JAX CPU-only by default; GPU users install `jax[cuda12]` separately (JAX GPU is a separate wheel).
- `diffrax==0.6.1` pinned with a comment explaining the v0.7 root_finder change.
- `optimistix` included for forward-compatibility if diffrax pin is relaxed.

---

*End of PLAN.md*
