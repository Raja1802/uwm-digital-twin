from __future__ import annotations

from pathlib import Path
import jax
from uwm.engine.ask import compile_mission_spec, run_ask_pipeline


def test_ask_pipeline_end_to_end(tmp_path: Path):
    """Acceptance Target #18: Every uwm ask run writes decision.json, report.html, and manifest.json."""
    query = "design a sample collector for a 500 m asteroid, at least 60 g, contact speed below 0.2 m/s, mass below 5 kg"
    spec = compile_mission_spec(query, confirm=False)

    key = jax.random.PRNGKey(42)
    record = run_ask_pipeline(spec, tmp_path, key=key)

    assert (tmp_path / "decision.json").exists()
    assert (tmp_path / "manifest.json").exists()
    assert (tmp_path / "report.html").exists()

    report_html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "Plotly" in report_html
    assert "Decision Record" in report_html
