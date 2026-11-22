from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import jax
from jax import export


class ExportError(Exception):
    """Raised when a layer or model cannot be exported."""

    layer_name: str
    reason: str

    def __init__(self, layer_name: str, reason: str) -> None:
        self.layer_name = layer_name
        self.reason = reason
        super().__init__(f"Export failed for {layer_name}: {reason}")


def export_to_hlo(
    model_fn: Callable[..., Any],
    sample_inputs: tuple[Any, ...],
    output_path: Path,
    *,
    method: str = "stablehlo",
    static_argnums: tuple[int, ...] = (),
) -> Path:
    """Export model to StableHLO via jax.export.

    Returns the path to the written file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if method.lower() == "stablehlo":
        try:
            # Prepare shape-dtype struct for inputs
            def _to_spec(x: Any) -> Any:
                if hasattr(x, "shape") and hasattr(x, "dtype"):
                    return jax.ShapeDtypeStruct(x.shape, x.dtype)
                return x

            specs = tuple(jax.tree_util.tree_map(_to_spec, inp) for inp in sample_inputs)
            jitted_fn = jax.jit(model_fn, static_argnums=static_argnums)
            exported = export.export(jitted_fn)(*specs)
            mlir_text = exported.mlir_module()
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(mlir_text)
            return output_path
        except Exception as e:
            raise ExportError("model", f"StableHLO export failed: {e}") from e
    elif method.lower() == "onnx":
        # Best-effort ONNX export
        raise ExportError(
            "model",
            "Direct JAX to ONNX export is not supported natively; use StableHLO as primary edge deployment path.",
        )
    else:
        raise ExportError("model", f"Unsupported export method: {method}")
