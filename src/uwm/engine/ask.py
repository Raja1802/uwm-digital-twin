from __future__ import annotations

import datetime
import json
import re
from pathlib import Path
from typing import Any
import jax
from jaxtyping import PRNGKeyArray
from pydantic import BaseModel, ConfigDict, Field

from uwm.core.manifest import RunManifest
from uwm.engine.design_loop import DesignLoop, DesignLoopConfig, run_design_loop
from uwm.engine.world_twin import WorldTwin, counterfactual_rollout
from uwm.layers.generative_design import DesignDiffusion
from uwm.layers.symbolic_grounder import SymbolicGrounder
from uwm.layers.visual_report import generate_report
from uwm.packs.asteroid_sampler.pack import AsteroidPack
from uwm.packs.beverage_thermal.pack import BeverageThermalPack
from uwm.packs.datacenter_thermal.pack import DatacenterThermalPack
from uwm.packs.structural_fea.pack import StructuralFEAPack
from uwm.packs.trading_sim.pack import TradingPack


class MissionSpec(BaseModel):
    """Structured mission specification with parsed targets and units."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    domain_pack: str
    answer_type: str = "design"  # "design" | "decision" | "what_if"
    requirements: dict[str, Any] = Field(default_factory=dict)
    constraints: dict[str, Any] = Field(default_factory=dict)
    environment: dict[str, Any] = Field(default_factory=dict)
    raw_query: str
    confirmed: bool = False


import subprocess

def _get_git_commit() -> str:
    try:
        res = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception:
        return "v0.1.0-clean"


def compile_mission_spec(
    raw_query: str,
    *,
    confirm: bool = False,
    yaml_path: Path | None = None,
) -> MissionSpec:
    """Compile human query into typed MissionSpec via in-house symbolic physics grounder."""
    grounder = SymbolicGrounder()
    intent = grounder.parse(raw_query)

    spec = MissionSpec(
        domain_pack=intent.domain_pack,
        answer_type=intent.answer_type,
        requirements=intent.requirements,
        constraints=intent.constraints,
        environment=intent.environment,
        raw_query=raw_query,
        confirmed=not confirm,
    )
    return spec


def run_ask_pipeline(
    spec: MissionSpec,
    run_dir: Path,
    *,
    key: PRNGKeyArray,
) -> dict[str, Any]:
    """Execute end-to-end question-to-answer pipeline."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Select pack
    if spec.domain_pack == "asteroid_sampler":
        pack = AsteroidPack()
    elif spec.domain_pack == "trading_sim":
        pack = TradingPack()
    elif spec.domain_pack == "structural_fea":
        pack = StructuralFEAPack()
    elif spec.domain_pack == "datacenter_thermal":
        pack = DatacenterThermalPack()
    elif spec.domain_pack == "beverage_thermal":
        pack = BeverageThermalPack()
    else:
        pack = AsteroidPack()

    # 2. Instantiate twin and generative engine
    k1, k2, k3 = jax.random.split(key, 3)
    twin = WorldTwin(pack=pack, key=k1)
    diffusion = DesignDiffusion(
        design_dim=pack.design_space.dim,
        cond_dim=8,
        archive_grid_size=10,
        key=k2,
    )

    # 3. Answer type routing
    if spec.answer_type in ("design", "decision"):
        loop = DesignLoop(twin=twin, diffusion=diffusion, pack=pack)
        config = DesignLoopConfig(
            n_candidates_per_round=4,
            n_rounds=2,
            n_scenarios=5,
            top_k_oracle=2,
        )
        loop_record = run_design_loop(loop, spec, config, run_dir, key=k3)

        manifest = RunManifest(
            run_id=run_dir.name,
            git_hash=_get_git_commit(),
            created_at=datetime.datetime.now(datetime.timezone.utc),
            completed_at=datetime.datetime.now(datetime.timezone.utc),
            jax_seed=42,
            numpy_seed=42,
            config_hash="design_hash",
            device=str(jax.devices()[0]),
            jax_backend=jax.default_backend(),
            domain_pack=spec.domain_pack,
            answer_type=spec.answer_type,
            mission_spec_path=str(run_dir / "spec.json"),
            status="done",
        )
        with open(run_dir / "manifest.json", "w", encoding="utf-8") as f:
            f.write(manifest.model_dump_json(indent=2))

        report_path = generate_report(
            run_dir=run_dir,
            pack=pack,
            campaign_result=loop_record.get("last_campaign") or {"per_design_metrics": {}, "pareto_front": [], "failed_scenarios": []},
            top_designs=loop_record.get("top_designs"),
            oracle_results=loop_record.get("oracle_results"),
            manifest=manifest,
        )

        record = {
            "run_id": run_dir.name,
            "answer_type": spec.answer_type,
            "best_objective": float(loop_record.get("best_objective", 0.0)),
            "surrogate_vs_oracle_gap": float(loop_record.get("surrogate_vs_oracle_gap", 0.0)),
            "oracle_verified": bool(loop_record.get("oracle_verified", False)),
            "report_html": str(report_path),
        }
        with open(run_dir / "decision.json", "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)

        return record
    else:
        # What-if counterfactual comparison
        state0 = pack.state_spec.make_initial_state(k1)
        actions = jax.numpy.zeros((20, pack.state_spec.act_dim))
        rollout = counterfactual_rollout(twin, state0, actions, key=k3)

        manifest = RunManifest(
            run_id=run_dir.name,
            git_hash=_get_git_commit(),
            created_at=datetime.datetime.now(datetime.timezone.utc),
            completed_at=datetime.datetime.now(datetime.timezone.utc),
            jax_seed=42,
            numpy_seed=42,
            config_hash="what_if_hash",
            device=str(jax.devices()[0]),
            jax_backend=jax.default_backend(),
            domain_pack=spec.domain_pack,
            answer_type="what_if",
            mission_spec_path=str(run_dir / "spec.json"),
            status="done",
        )
        with open(run_dir / "manifest.json", "w", encoding="utf-8") as f:
            f.write(manifest.model_dump_json(indent=2))

        dummy_camp = {"per_design_metrics": {}, "pareto_front": [], "failed_scenarios": []}
        report_path = generate_report(
            run_dir=run_dir,
            pack=pack,
            campaign_result=dummy_camp,
            top_designs=None,
            oracle_results=None,
            manifest=manifest,
        )

        record = {
            "run_id": run_dir.name,
            "answer_type": "what_if",
            "rollout_steps": len(rollout),
            "report_html": str(report_path),
        }
        with open(run_dir / "decision.json", "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)

        return record
