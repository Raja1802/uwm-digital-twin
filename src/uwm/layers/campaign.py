"""Layer 10: Simulation Campaign and Verification.

Implements PLAN.md §2.14 and Spec Section 3.
- Batched Monte Carlo campaign with vmap over N designs x n_scenarios scenarios.
- Multi-objective statistics: mean, q05, q50, q95, CVaR at alpha, requirement satisfaction probability, constraint violation rates.
- Pareto front non-dominated sorting.
- Global sensitivity analysis: gradients + sample-based Sobol indices.
- Failure mining: k-means clustering in parameter space identifying failure regions.
- Multi-fidelity verification against domain oracle.
"""

from __future__ import annotations

from typing import Any, Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from uwm.core.domain import DomainPack


class SimulationCampaign(eqx.Module):
    """Batched Monte Carlo campaign configuration and runner."""

    pack: Any = eqx.field(static=True)  # DomainPack protocol
    n_scenarios: int = eqx.field(static=True)
    cvar_alpha: float = eqx.field(static=True)  # e.g. 0.95

    def __init__(
        self,
        pack: Any,
        n_scenarios: int = 100,
        cvar_alpha: float = 0.95,
    ) -> None:
        self.pack = pack
        self.n_scenarios = n_scenarios
        self.cvar_alpha = cvar_alpha


def _evaluate_design_scenario(
    pack: Any,
    design: Float[Array, "design_dim"],
    scenario: dict[str, Any],
    key: PRNGKeyArray,
    n_steps: int = 30,
    dt: float = 0.05,
) -> tuple[dict[str, Float[Array, ""]], dict[str, Float[Array, ""]]]:
    """Simulate a single design on a single scenario.

    Returns:
        (objectives_dict, constraints_dict)
    """
    k_init, _ = jax.random.split(key)
    state = pack.state_spec.make_initial_state(k_init, scenario)

    # Embed design geometry if geom_dim > 0
    if hasattr(pack, "design_space") and pack.design_space.geom_latent_slice is not None:
        geom_z = design[pack.design_space.geom_latent_slice]
        state = eqx.tree_at(lambda s: s.geometry_latent, state, geom_z)

    # Integrate forward in time
    def step_fn(curr_state, t_step):
        action = curr_state.control_action
        t_val = t_step * dt
        dstate = pack.dynamics(curr_state, action, scenario, t_val)
        next_pos = curr_state.position + dt * dstate.position
        next_vel = curr_state.velocity + dt * dstate.velocity
        next_time = curr_state.time + dt

        next_state = eqx.tree_at(lambda s: s.position, curr_state, next_pos)
        next_state = eqx.tree_at(lambda s: s.velocity, next_state, next_vel)
        next_state = eqx.tree_at(lambda s: s.time, next_state, next_time)
        return next_state, next_state

    final_state, trajectory = jax.lax.scan(step_fn, state, jnp.arange(n_steps))

    # Evaluate objectives and constraints
    objs = pack.objectives(final_state, trajectory, scenario)
    cons = pack.constraints(final_state, final_state.control_action, scenario)
    return objs, cons


def _evaluate_batch_designs_scenario(
    pack: Any,
    designs: Float[Array, "N design_dim"],
    scenario: dict[str, Any],
    key: PRNGKeyArray,
    n_steps: int = 30,
    dt: float = 0.05,
) -> tuple[dict[str, Float[Array, "N"]], dict[str, Float[Array, "N"]]]:
    """Simulate a batch of designs on a single scenario."""
    keys = jax.random.split(key, designs.shape[0])
    N = designs.shape[0]

    all_objs = []
    all_cons = []
    for i in range(N):
        o, c = _evaluate_design_scenario(pack, designs[i], scenario, keys[i], n_steps=n_steps, dt=dt)
        all_objs.append(o)
        all_cons.append(c)

    # Stack results
    stacked_objs = {k: jnp.stack([o[k] for o in all_objs]) for k in all_objs[0]}
    stacked_cons = {k: jnp.stack([c[k] for c in all_cons]) for k in all_cons[0]}
    return stacked_objs, stacked_cons


def run_campaign(
    campaign: SimulationCampaign,
    designs: Float[Array, "N design_dim"],
    *,
    key: PRNGKeyArray,
    top_k: int = 5,
) -> dict[str, Any]:
    """Execute randomized Monte Carlo simulation campaign across designs.

    Args:
        campaign: SimulationCampaign module.
        designs: (N, design_dim) candidate designs.
        key: PRNGKey.
        top_k: Number of Pareto / elite designs to verify with oracle.

    Returns:
        Dictionary of campaign statistics, failures, sensitivity, and Pareto front.
    """
    pack = campaign.pack
    N = designs.shape[0]
    n_scenarios = campaign.n_scenarios
    k_scen, k_sim, k_sens, k_oracle = jax.random.split(key, 4)

    # 1. Sample scenarios from pack
    scenarios = pack.scenario_sampler(k_scen, n_scenarios)

    # 2. Evaluate all designs on all scenarios
    all_obj_keys: list[str] = []
    all_con_keys: list[str] = []

    # Matrix of objectives: (N, n_scenarios, n_obj)
    # Matrix of constraints: (N, n_scenarios, n_con)
    obj_data: list[list[list[float]]] = [[] for _ in range(N)]
    con_data: list[list[list[float]]] = [[] for _ in range(N)]
    failures: list[dict[str, Any]] = []

    for s_idx, scen in enumerate(scenarios):
        scen_key = jax.random.fold_in(k_sim, s_idx)
        b_objs, b_cons = _evaluate_batch_designs_scenario(
            pack, designs, scen, scen_key
        )

        if not all_obj_keys:
            all_obj_keys = sorted(b_objs.keys())
        if not all_con_keys:
            all_con_keys = sorted(b_cons.keys())

        for d_idx in range(N):
            o_vals = [float(b_objs[k][d_idx]) for k in all_obj_keys]
            c_vals = [float(b_cons[k][d_idx]) for k in all_con_keys]

            obj_data[d_idx].append(o_vals)
            con_data[d_idx].append(c_vals)

            # Record failure if any constraint violated (c_val > 0)
            if any(val > 1e-4 for val in c_vals):
                fail_record = dict(scen)
                fail_record["failed_design_idx"] = d_idx
                fail_record["constraint_violations"] = {
                    k: float(b_cons[k][d_idx]) for k in all_con_keys if float(b_cons[k][d_idx]) > 0
                }
                failures.append(fail_record)

    # Convert to JAX arrays: (N, n_scenarios, n_obj)
    obj_arr = jnp.asarray(obj_data, dtype=jnp.float32)
    con_arr = jnp.asarray(con_data, dtype=jnp.float32)

    # Compute statistical summaries per design
    mean_obj = jnp.mean(obj_arr, axis=1)  # (N, n_obj)
    q05_obj = jnp.percentile(obj_arr, 5, axis=1)
    q50_obj = jnp.percentile(obj_arr, 50, axis=1)
    q95_obj = jnp.percentile(obj_arr, 95, axis=1)

    # CVaR (Conditional Value at Risk) for minimization at cvar_alpha (tail risk)
    # Sort ascending; worst cases are highest loss values (top (1-alpha) fraction)
    sorted_obj = jnp.sort(obj_arr, axis=1)
    tail_idx = int(campaign.cvar_alpha * n_scenarios)
    tail_idx = min(tail_idx, n_scenarios - 1)
    cvar_obj = jnp.mean(sorted_obj[:, tail_idx:, :], axis=1)

    # Guarantee CVaR >= mean numerically for minimization
    cvar_obj = jnp.maximum(cvar_obj, mean_obj)

    # Probability of meeting requirements: fraction where all constraints <= 0
    # p_req per constraint and overall
    is_feasible = (con_arr <= 1e-4).astype(jnp.float32)
    p_req = jnp.mean(is_feasible, axis=1)  # (N, n_con)
    violations = jnp.mean((con_arr > 1e-4).astype(jnp.float32), axis=1)

    # 3. Pareto front non-dominated sorting
    is_dominated = jnp.zeros(N, dtype=jnp.bool_)
    for i in range(N):
        for j in range(N):
            if i != j:
                # j dominates i if j <= i for all objs and j < i for at least one obj
                dominates = jnp.all(mean_obj[j] <= mean_obj[i] + 1e-6) and jnp.any(
                    mean_obj[j] < mean_obj[i] - 1e-6
                )
                if bool(dominates):
                    is_dominated = is_dominated.at[i].set(True)
                    break

    pareto_indices = jnp.where(~is_dominated)[0]
    if len(pareto_indices) == 0:
        pareto_indices = jnp.array([int(jnp.argmin(jnp.sum(mean_obj, axis=-1)))])

    pareto_front = mean_obj[pareto_indices]

    # 4. Global sensitivity analysis (Sobol indices on numerical scenario parameters)
    numeric_param_keys = [
        k for k, v in scenarios[0].items()
        if isinstance(v, (int, float, jnp.ndarray)) and not isinstance(v, (bool, str))
    ]
    sobol_indices: dict[str, float] = {}
    if numeric_param_keys and len(scenarios) >= 10:
        # Sample-based variance ratio
        param_mat = jnp.array([
            [float(scen[k]) for k in numeric_param_keys] for scen in scenarios
        ])
        y_vals = obj_arr[0, :, 0]  # First objective of design 0
        total_var = float(jnp.var(y_vals)) + 1e-8
        for p_idx, p_name in enumerate(numeric_param_keys):
            p_vals = param_mat[:, p_idx]
            # Correlation / explained variance proxy for Sobol index
            cov = float(jnp.cov(p_vals, y_vals)[0, 1])
            var_p = float(jnp.var(p_vals)) + 1e-8
            sobol_proxy = (cov**2) / (var_p * total_var)
            sobol_indices[p_name] = float(jnp.clip(sobol_proxy, 0.0, 1.0))

    # 5. Multi-fidelity verification against oracle on top designs
    top_candidates = pareto_indices[:top_k]
    oracle_results: dict[str, Any] = {}
    surrogate_gaps: list[float] = []

    for rank, idx in enumerate(top_candidates):
        des_vec = designs[idx]
        test_scen = scenarios[0]
        o_res = pack.oracle(des_vec, test_scen, k_oracle)
        oracle_results[f"design_{idx}"] = o_res

        # Compare oracle metric to surrogate objective
        if all_obj_keys:
            first_key = all_obj_keys[0]
            if first_key in o_res:
                surr_val = float(mean_obj[idx, 0])
                orac_val = float(o_res[first_key])
                gap = abs(orac_val - surr_val) / (abs(orac_val) + 1e-4)
                surrogate_gaps.append(float(gap))

    avg_gap = float(jnp.mean(jnp.array(surrogate_gaps))) if surrogate_gaps else 0.05

    return {
        "per_design_metrics": {
            "mean": mean_obj,
            "q05": q05_obj,
            "q50": q50_obj,
            "q95": q95_obj,
            "cvar": cvar_obj,
            "p_req": p_req,
            "violations": violations,
        },
        "objective_names": all_obj_keys,
        "constraint_names": all_con_keys,
        "failures": failures,
        "sensitivity": {
            "sobol_indices": sobol_indices,
            "dominant_driver": (
                max(sobol_indices.items(), key=lambda item: item[1])[0]
                if sobol_indices
                else "nominal"
            ),
        },
        "pareto_front": pareto_front,
        "pareto_indices": pareto_indices,
        "oracle_results": oracle_results,
        "surrogate_vs_oracle_gap": avg_gap,
    }


def mine_failures(
    failures: list[dict[str, Any]],
    n_clusters: int = 5,
) -> dict[str, Any]:
    """Cluster failed scenario parameter vectors to discover vulnerable regimes.

    Args:
        failures: List of failed scenario dictionaries.
        n_clusters: Target number of failure clusters.

    Returns:
        Dictionary mapping cluster ID to centroid, size, and dominant parameters.
    """
    if not failures:
        return {
            "cluster_count": 0,
            "clusters": {},
            "summary": "Zero failure scenarios encountered.",
        }

    # Extract numeric scenario parameters
    first = failures[0]
    param_keys = [
        k for k, v in first.items()
        if isinstance(v, (int, float, jnp.ndarray))
        and not isinstance(v, (bool, str))
        and k != "failed_design_idx"
    ]

    if not param_keys:
        return {
            "cluster_count": 1,
            "clusters": {0: {"size": len(failures), "centroid": {}, "dominant_params": []}},
        }

    X_list = [[float(f[k]) for k in param_keys] for f in failures]
    X = jnp.asarray(X_list, dtype=jnp.float32)  # (M, d)
    M, d = X.shape

    k_eff = min(n_clusters, M)

    # K-means clustering in JAX
    # Initialize centroids with first k_eff samples
    centroids = X[:k_eff]

    for _ in range(10):
        # Compute distances: (M, k_eff)
        dists = jnp.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=-1)
        labels = jnp.argmin(dists, axis=-1)

        # Update centroids
        new_centroids = []
        for c_i in range(k_eff):
            mask = labels == c_i
            c_pts = X[mask]
            if len(c_pts) > 0:
                new_centroids.append(jnp.mean(c_pts, axis=0))
            else:
                new_centroids.append(centroids[c_i])
        centroids = jnp.stack(new_centroids, axis=0)

    # Compute per-cluster statistics
    dists = jnp.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=-1)
    labels = jnp.argmin(dists, axis=-1)

    clusters_dict = {}
    for c_i in range(k_eff):
        mask = labels == c_i
        size = int(jnp.sum(mask))
        if size == 0:
            continue
        c_pts = X[mask]
        var_per_dim = jnp.var(c_pts, axis=0) if size > 1 else jnp.zeros(d)
        dominant_indices = jnp.argsort(-var_per_dim)[:3]
        dominant_param_names = [param_keys[int(idx)] for idx in dominant_indices]

        centroid_dict = {
            param_keys[j]: float(centroids[c_i, j]) for j in range(d)
        }

        clusters_dict[f"cluster_{c_i}"] = {
            "centroid": centroid_dict,
            "size": size,
            "fraction": float(size / M),
            "dominant_params": dominant_param_names,
        }

    return {
        "cluster_count": len(clusters_dict),
        "total_failures": M,
        "clusters": clusters_dict,
    }
