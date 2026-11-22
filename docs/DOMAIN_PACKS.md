# Domain Packs Guide

The Universal World Model (`uwm`) framework achieves universal reusability across physical and decision domains via **Domain Packs**. 

A Domain Pack is a self-contained module that implements the `DomainPack` protocol defined in [`uwm.core.domain`](../src/uwm/core/domain.py). All core layers (Layers 1–11) and the Design-Build-Test-Adjust (DBTA) loop interact solely through this protocol.

---

## 1. Protocol Methods Checklist

Every Domain Pack must implement all 8 protocol attributes and methods:

| Method / Property | Return Type | Description |
|---|---|---|
| `name` | `str` | Unique domain identifier (e.g., `"asteroid_sampler"`, `"trading_sim"`) |
| `state_spec` | `StateSpec` | Defines fixed array shapes for `WorldState` fields |
| `inactive_layers` | `dict[str, str]` | Declares inactive layers with documented scientific reasons |
| `dynamics(state, action, params, t)` | `WorldState` | Pure, JAX-differentiable equations of motion (RHS) |
| `constraints(state, action, params)` | `dict[str, Float[Array, ""]]` | Hard boundaries; feasible if and only if all values $\le 0$ |
| `objectives(state, trajectory, params)` | `dict[str, Float[Array, ""]]` | Scalar metrics to minimize during optimization |
| `scenario_sampler(key, n)` | `list[dict[str, Any]]` | Generates randomized Monte Carlo scenario parameters |
| `design_space` | `DesignSpaceSpec` | Dimensionality, lower/upper bounds, and geometry slice |
| `oracle(design_vec, scenario, key)` | `dict[str, Any]` | High-fidelity simulator verifying top designs |
| `renderers` | `dict[str, Callable]` | Visualization hooks for Layer 11 visual reports |

---

## 2. Inactive Layers Policy

In accordance with Spec Section 0, **stubs and mocks are strictly prohibited**. If a layer is genuinely inapplicable to a domain (e.g., Layer 3 materials degradation in financial trading), the pack explicitly declares it in `inactive_layers`:

```python
@property
def inactive_layers(self) -> dict[str, str]:
    return {
        "L3": "Financial assets experience no mechanical stress or material wear."
    }
```

---

## 3. High-Fidelity Verification: The Oracle Ladder

Every Domain Pack specifies a multi-fidelity ladder:
1. **Surrogate Model:** Evaluated rapidly in `objectives()` during design loops and Monte Carlo campaigns ($10^3 - 10^5$ rollouts).
2. **Oracle Simulator:** High-fidelity ground truth simulator evaluated in `oracle()` on the top $K$ Pareto designs (e.g., particle DEM simulation for granular asteroid regolith, high-resolution CFD, or order-book tick replay).

The surrogate-versus-oracle gap:
$$\text{Gap} = \frac{|\text{Oracle} - \text{Surrogate}|}{\max(|\text{Oracle}|, \epsilon)}$$
is logged in `metrics.json` and featured in the final Decision Record.

---

## 4. Step-by-Step Pack Authoring Guide

1. **Copy the Template:** Copy `src/uwm/packs/_template/` to `src/uwm/packs/<your_pack_name>/`.
2. **Define StateSpec:** Fix kinematics, geometry latent dimension, boundary parameters, and auxiliary fields in `YourStateSpec`.
3. **Implement Dynamics & ODE:** Write pure JAX functions without side effects or Python control flow on traced arrays.
4. **Implement Constraints & Objectives:** Define scalar metrics to evaluate candidate fitness.
5. **Implement Granular/Physics Oracle:** Provide a high-fidelity ground truth simulator for verification.
6. **Write Unit and Invariant Tests:** Add `tests/packs/test_<your_pack_name>.py` testing state shapes, absence of NaNs, and surrogate-oracle gaps.
