from __future__ import annotations

import datetime
from typing import Any
from pydantic import BaseModel, ConfigDict, Field


class RunManifest(BaseModel):
    """Written to runs/<id>/manifest.json at the start of a run and updated on completion."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    run_id: str
    git_hash: str
    created_at: datetime.datetime
    completed_at: datetime.datetime | None = None

    # Reproducibility
    jax_seed: int
    numpy_seed: int
    config_hash: str  # sha256 of serialized config dict
    device: str  # e.g. "TFRT_CPU_0"
    jax_backend: str  # "cpu", "gpu", "tpu"

    # Library versions (filled at runtime)
    lib_versions: dict[str, str] = Field(default_factory=dict)  # {"jax": "0.4.35", ...}

    # Task
    domain_pack: str  # e.g. "asteroid_sampler"
    answer_type: str  # "design" | "decision" | "what_if"
    mission_spec_path: str  # path to compiled spec YAML or JSON

    # Outputs
    decision_json_path: str | None = None
    report_html_path: str | None = None
    metrics_json_path: str | None = None

    # Status
    status: str = "running"  # "running" | "done" | "failed"
    error: str | None = None
