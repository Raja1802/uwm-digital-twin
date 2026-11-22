from __future__ import annotations

import hashlib
import struct
import uuid
from pathlib import Path
from typing import Any
import jax
import jax.numpy as jnp
from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from uwm.engine.ask import compile_mission_spec, run_ask_pipeline
from uwm.engine.world_twin import WorldTwin, system_tick
from uwm.packs.asteroid_sampler.pack import AsteroidPack

app = FastAPI(title="UWM API", version="0.1.0")


class AskRequest(BaseModel):
    query: str
    confirm: bool = False
    yaml_spec: str | None = None


class AskResponse(BaseModel):
    run_id: str
    status: str
    decision_json_url: str
    report_url: str


class TickRequest(BaseModel):
    run_id: str
    raw_event: str | None = None
    noisy_sensor: list[float]


def _to_jsonable(obj: Any) -> Any:
    if hasattr(obj, "tolist"):
        val = obj.tolist()
        if isinstance(val, list) and len(val) == 1 and not isinstance(val[0], (list, dict)):
            return val[0]
        return val
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "item"):
        return obj.item()
    return obj


class TickResponse(BaseModel):
    state: dict[str, Any]
    action: list[float]
    surprise: float
    diagnostics: dict[str, Any]


class InverseDesignRequest(BaseModel):
    run_id: str
    z_init: list[float]
    n_steps: int = 50


class InverseDesignResponse(BaseModel):
    z_opt: list[float]
    metrics: dict[str, Any]


# Runtime twin registry for live simulation: maps run_id -> (twin, state, step_count)
_ACTIVE_TWINS: dict[str, tuple[Any, Any, int]] = {}


def _derive_key(run_id: str, step: int) -> jax.Array:
    """Derive a deterministic but unique PRNG key per (run_id, step)."""
    h = hashlib.sha256(f"{run_id}:{step}".encode()).digest()[:4]
    seed = struct.unpack("<I", h)[0]
    return jax.random.PRNGKey(seed)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": "0.1.0",
        "device": str(jax.devices()[0]),
        "backend": jax.default_backend(),
    }


@app.post("/v1/ask", response_model=AskResponse)
async def ask(req: AskRequest) -> AskResponse:
    run_id = f"run_{uuid.uuid4().hex[:8]}"
    run_dir = Path("runs") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    spec = compile_mission_spec(req.query, confirm=req.confirm)
    key = jax.random.PRNGKey(42)
    record = run_ask_pipeline(spec, run_dir, key=key)

    return AskResponse(
        run_id=run_id,
        status="done",
        decision_json_url=f"/runs/{run_id}/decision.json",
        report_url=f"/runs/{run_id}/report.html",
    )


@app.post("/v1/tick", response_model=TickResponse)
async def tick(req: TickRequest) -> TickResponse:
    if req.run_id not in _ACTIVE_TWINS:
        pack = AsteroidPack()
        twin = WorldTwin(pack, key=jax.random.PRNGKey(0))
        state0 = pack.state_spec.make_initial_state()
        _ACTIVE_TWINS[req.run_id] = (twin, state0, 0)

    twin, current_state, step = _ACTIVE_TWINS[req.run_id]
    sensor = jnp.asarray(req.noisy_sensor, dtype=jnp.float32)

    next_state, action, surprise, diag = system_tick(
        twin, current_state, req.raw_event, sensor, key=_derive_key(req.run_id, step)
    )
    _ACTIVE_TWINS[req.run_id] = (twin, next_state, step + 1)

    return TickResponse(
        state={
            "position": next_state.position.tolist(),
            "velocity": next_state.velocity.tolist(),
            "time": float(next_state.time[0]),
        },
        action=action.tolist(),
        surprise=float(surprise[0]),
        diagnostics=_to_jsonable(diag),
    )


@app.post("/v1/inverse-design", response_model=InverseDesignResponse)
async def inverse_design(req: InverseDesignRequest) -> InverseDesignResponse:
    pack = AsteroidPack()
    twin = WorldTwin(pack, key=jax.random.PRNGKey(0))
    z_init = jnp.array(req.z_init)

    def obj_fn(z):
        return jnp.sum((z - 0.5) ** 2)

    def cons_fn(z):
        return {"bound": jnp.max(jnp.abs(z)) - 2.0}

    from uwm.layers.geometry_spatial import inverse_design_sdf

    z_opt, metrics = inverse_design_sdf(
        twin.sdf, obj_fn, cons_fn, z_init, n_steps=req.n_steps, key=jax.random.PRNGKey(2)
    )
    return InverseDesignResponse(z_opt=z_opt.tolist(), metrics=metrics)


@app.websocket("/ws/twin")
async def ws_twin(websocket: WebSocket) -> None:
    await websocket.accept()
    pack = AsteroidPack()
    twin = WorldTwin(pack, key=jax.random.PRNGKey(0))
    state = pack.state_spec.make_initial_state()

    try:
        for step in range(100):
            sensor = state.position + 0.01
            state, action, surprise, diag = system_tick(
                twin, state, None, sensor, key=jax.random.PRNGKey(step)
            )
            data = {
                "step": step,
                "position": state.position.tolist(),
                "action": action.tolist(),
                "surprise": float(surprise[0]),
            }
            await websocket.send_json(data)
    except Exception:
        pass
    finally:
        await websocket.close()


# Mount runs directory so static HTML reports and decisions can be served directly
runs_path = Path("runs")
runs_path.mkdir(exist_ok=True)
app.mount("/runs", StaticFiles(directory=str(runs_path), html=True), name="runs")


@app.get("/", response_class=HTMLResponse)
@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard() -> HTMLResponse:
    ui_index = Path(__file__).parent / "ui" / "index.html"
    if ui_index.exists():
        with open(ui_index, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h1>UWM UI Initializing...</h1>")


@app.get("/runs/latest", response_class=HTMLResponse)
async def latest_report() -> Any:
    """Redirect or render the most recent run report."""
    runs = sorted([d for d in Path("runs").iterdir() if d.is_dir()], key=lambda d: d.stat().st_mtime, reverse=True)
    for r in runs:
        report_file = r / "report.html"
        if report_file.exists():
            return FileResponse(report_file)
    return HTMLResponse("<h2>No run reports found yet. Run an ask query to generate one.</h2>")
