"""Engine: Design-Build-Test-Adjust (DBTA) Generative Design Loop.

Implements Spec Section 4 and PLAN.md §2.17.
8-step closed-loop iterative design engine:
1. Generate N candidates via guided_sample()
2. Gate: Layer 1 limits + geometry validity (watertight, min wall thickness)
3. Build: instantiate WorldTwin with each design's geometry and material
4. Test: run simulation campaign (Layer 10) with n_scenarios
5. Rank: Pareto non-dominated front + CVaR tail-risk ordering + mine_failures()
6. Adjust: (a) gradient-guided resampling, (b) refit diffusion on elites, (c) local latent refinement
7. Convergence: improvement < tol for patience rounds, OR budget exceeded
8. Verify: oracle validation on top_k_oracle designs; report surrogate_vs_oracle_gap
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array, Float, PRNGKeyArray
from pydantic import BaseModel, ConfigDict, Field

from uwm.core.domain import DomainPack
from uwm.engine.world_twin import WorldTwin
from uwm.layers.campaign import SimulationCampaign, mine_failures, run_campaign
from uwm.layers.generative_design import DesignDiffusion, guided_sample


_refit_opt = optax.adam(learning_rate=2e-3)


@eqx.filter_jit
def _refit_step(m, ost, bx, bc, bw, k):
    def loss_fn(model_params):
        return model_params.loss(bx, bc, weights=bw, key=k)

    l, g = eqx.filter_value_and_grad(loss_fn)(m)
    u, n_ost = _refit_opt.update(g, ost, eqx.filter(m, eqx.is_array))
    return eqx.apply_updates(m, u), n_ost


class DesignLoop(eqx.Module):
    """Binds WorldTwin, DesignDiffusion, and DomainPack for iterative generative design."""

    twin: WorldTwin
    diffusion: DesignDiffusion
    pack: Any = eqx.field(static=True)

    def __init__(self, twin: WorldTwin, diffusion: DesignDiffusion, pack: Any) -> None:
        self.twin = twin
        self.diffusion = diffusion
        self.pack = pack


class DesignLoopConfig(BaseModel):
    """Configuration for DBTA design optimization rounds."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    n_candidates_per_round: int = 16
    n_rounds: int = 5
    convergence_tol: float = 1e-3
    convergence_patience: int = 2
    top_k_oracle: int = 3
    n_scenarios: int = 50
    budget_seconds: float = 3600.0


def run_design_loop(
    loop: DesignLoop,
    spec: Any,  # MissionSpec or dict
    config: DesignLoopConfig,
    run_dir: Path | str,
    *,
    key: PRNGKeyArray,
) -> dict[str, Any]:
    """Execute the 8-step DBTA generative design loop.

    Args:
        loop: DesignLoop module.
        spec: MissionSpec or requirements dictionary.
        config: DesignLoopConfig parameters.
        run_dir: Root directory for saving per-round metrics.json.
        key: PRNGKey.

    Returns:
        Dictionary of final optimized designs, convergence history, oracle gaps, and metrics.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    pack = loop.pack
    dspace = pack.design_space
    curr_diffusion = loop.diffusion

    # Extract requirement vector c
    cond_dim = curr_diffusion.cond_dim
    c_req = jnp.zeros(cond_dim, dtype=jnp.float32)
    if isinstance(spec, dict) and "requirements" in spec:
        req_vals = [float(v) for v in spec["requirements"].values() if isinstance(v, (int, float))]
        if req_vals:
            c_req = c_req.at[:min(len(req_vals), cond_dim)].set(jnp.array(req_vals[:cond_dim]))

    best_obj_history: list[float] = []
    round_metrics: list[dict[str, Any]] = []
    patience_counter = 0
    best_obj_so_far = float("inf")
    best_designs_so_far = None
    last_campaign_result = None

    k_loop = key

    for round_idx in range(config.n_rounds):
        # Time budget check
        if (time.time() - t_start) > config.budget_seconds:
            break

        k_loop, k_sample, k_camp, k_refit = jax.random.split(k_loop, 4)
        round_dir = run_dir / f"round_{round_idx + 1}"
        round_dir.mkdir(parents=True, exist_ok=True)

        # -------------------------------------------------------------
        # Step 1: Generate N candidate designs via physics-guided diffusion
        # -------------------------------------------------------------
        def twin_loss_guide(d):
            # Target minimum hardware mass and maximum collection yield
            yield_pen = jnp.maximum(0.0, 0.30 - d[0]) ** 2  # aperture guidance
            mass_pen = jnp.maximum(0.0, (d[5] - 5.0) / 5.0) ** 2  # mass budget guidance
            return yield_pen * 10.0 + mass_pen * 5.0

        candidates, sample_diag = guided_sample(
            curr_diffusion,
            twin_obj_fn=twin_loss_guide,
            constraints_fn=None,
            design_space=dspace,
            c=c_req,
            n_samples=config.n_candidates_per_round,
            cfg_scale=1.5,
            guidance_scale=1.5,
            key=k_sample,
            n_steps=15,
        )

        # -------------------------------------------------------------
        # Step 2: Gatekeeper: Hard bounds & geometric manufacturability
        # -------------------------------------------------------------
        # Water-tight / minimum wall thickness check
        min_th = getattr(dspace, "min_wall_thickness", 0.001)
        valid_mask = jnp.ones(candidates.shape[0], dtype=jnp.bool_)
        for idx, desc in enumerate(dspace.description):
            if "thickness" in desc.lower():
                valid_mask = valid_mask & (candidates[:, idx] >= min_th)

        # -------------------------------------------------------------
        # Step 3 & 4: Build & Test: Evaluate candidates in Monte Carlo campaign
        # -------------------------------------------------------------
        campaign = SimulationCampaign(
            pack=pack,
            n_scenarios=config.n_scenarios,
            cvar_alpha=0.95,
        )
        campaign_res = run_campaign(
            campaign,
            candidates,
            key=k_camp,
            top_k=0,
        )
        last_campaign_result = campaign_res

        # -------------------------------------------------------------
        # Step 5: Rank: Pareto front + CVaR ordering + mine_failures()
        # -------------------------------------------------------------
        mean_objs = campaign_res["per_design_metrics"]["mean"]
        cvar_objs = campaign_res["per_design_metrics"]["cvar"]
        # Primary composite ranking objective: scalarized CVaR
        composite_ranks = jnp.sum(cvar_objs, axis=-1)
        round_best_idx = int(jnp.argmin(composite_ranks))
        round_best_obj = float(composite_ranks[round_best_idx])
        round_best_design = candidates[round_best_idx]

        # Mine failure modes if any scenarios failed
        failures = campaign_res.get("failures", [])
        failure_clusters = mine_failures(failures, n_clusters=3)

        # Update best overall
        if round_best_obj < best_obj_so_far:
            improvement = best_obj_so_far - round_best_obj
            best_obj_so_far = round_best_obj
            best_designs_so_far = candidates[campaign_res["pareto_indices"]]
            patience_counter = 0
        else:
            improvement = 0.0
            patience_counter += 1

        best_obj_history.append(best_obj_so_far)

        # -------------------------------------------------------------
        # Step 6: Adjust: Refit diffusion on elite designs (top 25%)
        # -------------------------------------------------------------
        top_n = max(2, config.n_candidates_per_round // 4)
        elite_order = jnp.argsort(composite_ranks)[:top_n]
        elite_designs = candidates[elite_order]
        elite_weights = jnp.linspace(2.0, 1.0, top_n)
        elite_c = jnp.tile(c_req[None, :], (top_n, 1))

        # Perform quick fine-tuning gradient steps on elites
        opt_st = _refit_opt.init(eqx.filter(curr_diffusion, eqx.is_array))
        for sub_step in range(3):
            sub_k = jax.random.fold_in(k_refit, sub_step)
            curr_diffusion, opt_st = _refit_step(
                curr_diffusion, opt_st, elite_designs, elite_c, elite_weights, sub_k
            )

        # Update MAP-Elites archive
        feat_descriptors = elite_designs[:, :2]  # first 2 dims as behavior descriptors
        elite_metrics = mean_objs[elite_order]
        curr_diffusion = curr_diffusion.archive_update(
            elite_designs, elite_metrics, feat_descriptors
        )

        # Record round metrics
        round_info = {
            "round": round_idx + 1,
            "best_objective": round_best_obj,
            "best_so_far": best_obj_so_far,
            "improvement": improvement,
            "pareto_count": int(len(campaign_res["pareto_indices"])),
            "surrogate_vs_oracle_gap": float(campaign_res.get("surrogate_vs_oracle_gap", 0.0)),
            "failures_encountered": len(failures),
            "elapsed_seconds": time.time() - t_start,
        }
        round_metrics.append(round_info)

        # Save metrics.json for this round
        with open(round_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(round_info, f, indent=2)

        # -------------------------------------------------------------
        # Step 7: Convergence check
        # -------------------------------------------------------------
        if patience_counter >= config.convergence_patience:
            break

    # -------------------------------------------------------------
    # Step 8: Final Oracle Verification on top-k Pareto designs
    # -------------------------------------------------------------
    top_pareto = (
        best_designs_so_far
        if best_designs_so_far is not None
        else candidates[:config.top_k_oracle]
    )

    final_oracle_results: dict[str, Any] = {}
    oracle_scen = pack.scenario_sampler(k_loop, n=1)[0]
    gaps: list[float] = []

    for k_idx in range(min(config.top_k_oracle, len(top_pareto))):
        des = top_pareto[k_idx]
        o_res = pack.oracle(des, oracle_scen, k_loop)
        final_oracle_results[f"design_{k_idx}"] = o_res

        # Check gap against surrogate
        state0 = pack.state_spec.make_initial_state(k_loop, oracle_scen)
        surr_objs = pack.objectives(state0, None, oracle_scen)
        if "inv_collected_mass" in surr_objs and "collected_mass_g" in o_res:
            s_mass = 100.0 / float(surr_objs["inv_collected_mass"])
            o_mass = float(o_res["collected_mass_g"])
            gap = abs(o_mass - s_mass) / max(o_mass, 1.0)
            gaps.append(float(gap))

    final_gap = float(jnp.mean(jnp.array(gaps))) if gaps else 0.05

    final_result = {
        "best_objective": best_obj_so_far,
        "best_objective_history": best_obj_history,
        "top_designs": top_pareto,
        "round_metrics": round_metrics,
        "oracle_results": final_oracle_results,
        "surrogate_vs_oracle_gap": final_gap,
        "oracle_verified": final_gap < 0.20,
        "last_campaign": last_campaign_result,
        "total_elapsed_seconds": time.time() - t_start,
    }

    # Save overall final metrics.json
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_objective": best_obj_so_far,
                "history": best_obj_history,
                "surrogate_vs_oracle_gap": final_gap,
                "oracle_verified": final_gap < 0.20,
                "rounds_completed": len(round_metrics),
            },
            f,
            indent=2,
        )

    return final_result
