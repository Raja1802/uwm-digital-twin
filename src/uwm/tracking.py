"""UWM v3 SciML Experiment Tracking with MLflow.

Logs git commit hash, dataset SHA-256 checksums, Hydra configs, training parameters,
and pre-registered benchmark metrics across training runs and evaluations.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from typing import Any

import mlflow


def get_git_commit_hash() -> str:
    """Retrieve the current Git commit SHA, or 'unknown' if not in a repository."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown_or_dirty"


def compute_file_sha256(filepath: str | Path) -> str:
    """Compute standard SHA-256 hash of a dataset or artifact file."""
    p = Path(filepath)
    if not p.exists() or not p.is_file():
        return "none"
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


class MLflowTracker:
    """Lightweight MLflow tracking wrapper ensuring strict data provenance."""

    def __init__(
        self,
        experiment_name: str = "uwm_thermal_surrogate",
        tracking_uri: str | None = None,
    ) -> None:
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
        os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
        os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment_name)
        self.active_run = None

    def start_run(
        self,
        run_name: str | None = None,
        config: dict[str, Any] | None = None,
        dataset_path: str | Path | None = None,
        tags: dict[str, str] | None = None,
    ) -> mlflow.ActiveRun:
        """Start a new tracked MLflow run with git and dataset provenance."""
        run_tags = tags or {}
        run_tags["git_commit"] = get_git_commit_hash()
        if dataset_path:
            run_tags["dataset_sha256"] = compute_file_sha256(dataset_path)

        self.active_run = mlflow.start_run(run_name=run_name, tags=run_tags)

        if config:
            flat_params = self._flatten_dict(config)
            mlflow.log_params(flat_params)

        return self.active_run

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Log numeric benchmark and training loss metrics."""
        cleaned = {k: float(v) for k, v in metrics.items() if v is not None}
        mlflow.log_metrics(cleaned, step=step)

    def log_artifact(self, local_path: str | Path) -> None:
        """Log an artifact file (e.g. decision.json, plot PNG, report HTML)."""
        if Path(local_path).exists():
            mlflow.log_artifact(str(local_path))

    def end_run(self) -> None:
        """End active run."""
        if mlflow.active_run():
            mlflow.end_run()
        self.active_run = None

    @staticmethod
    def _flatten_dict(d: dict[str, Any], parent_key: str = "", sep: str = ".") -> dict[str, Any]:
        items: list[tuple[str, Any]] = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(MLflowTracker._flatten_dict(v, new_key, sep=sep).items())
            else:
                items.append((new_key, str(v) if isinstance(v, (list, tuple)) else v))
        return dict(items)
