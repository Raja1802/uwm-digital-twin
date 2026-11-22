from __future__ import annotations

from pathlib import Path
import jax.numpy as jnp
from uwm.core.export import export_to_hlo


def test_export_to_stablehlo(tmp_path: Path):
    def simple_model(x):
        return jnp.sin(x) + 2.0 * x

    sample = (jnp.zeros((4,), dtype=jnp.float32),)
    out_file = tmp_path / "simple_model.mlirbc"
    exported_path = export_to_hlo(simple_model, sample, out_file)

    assert exported_path.exists()
    content = exported_path.read_text(encoding="utf-8")
    assert "func.func" in content or "module" in content
