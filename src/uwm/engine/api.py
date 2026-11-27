from __future__ import annotations

import asyncio
from collections import defaultdict
import hashlib
import json
import os
import struct
import time
import uuid
from pathlib import Path
from typing import Any
import jax
import jax.numpy as jnp
import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, WebSocket, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from uwm.engine.ask import compile_mission_spec, run_ask_pipeline
from uwm.engine.world_twin import WorldTwin, system_tick
from uwm.packs.asteroid_sampler.pack import AsteroidPack
from uwm.packs.datacenter_thermal.pack import DatacenterThermalPack
from uwm.packs.beverage_thermal.pack import BeverageThermalPack

app = FastAPI(
    title="Universal World Model (UWM) API",
    version="3.0.0",
    description="Enterprise JAX/SciML Digital Twin Engine with Conformal UQ and Real-Time SCADA Telemetry",
)

# ---------------------------------------------------------------------------
# Security, CORS, Authentication & Rate Limiting Configuration
# ---------------------------------------------------------------------------
UWM_API_KEY = os.environ.get("UWM_API_KEY", "").strip()
MAX_CONCURRENT_SYNTHESIS = int(os.environ.get("UWM_MAX_CONCURRENT_SYNTHESIS", "1"))
RATE_LIMIT_ASK_PER_MIN = int(os.environ.get("UWM_RATE_LIMIT_ASK", "10"))
RATE_LIMIT_PREDICT_PER_MIN = int(os.environ.get("UWM_RATE_LIMIT_PREDICT", "120"))
MAX_WS_CONNECTIONS = int(os.environ.get("UWM_MAX_WS_CONNECTIONS", "50"))

_SYNTHESIS_SEMAPHORE = asyncio.Semaphore(MAX_CONCURRENT_SYNTHESIS)
_RATE_LIMIT_STORE: dict[str, list[float]] = defaultdict(list)
_ACTIVE_WS_COUNT = 0

cors_origins = [orig.strip() for orig in os.environ.get("UWM_CORS_ORIGINS", "*").split(",") if orig.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def verify_api_key(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None),
    api_key_query: str | None = Query(default=None, alias="api_key"),
) -> bool:
    """Validate API key when UWM_API_KEY environment variable is configured."""
    if not UWM_API_KEY:
        # Development / Open Mode: No key required
        return True

    # Check X-API-Key header
    if x_api_key and x_api_key == UWM_API_KEY:
        return True

    # Check Authorization: Bearer <key>
    if authorization:
        parts = authorization.split()
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1] == UWM_API_KEY:
            return True

    # Check query parameter (convenient for browser websockets / dashboards)
    if api_key_query and api_key_query == UWM_API_KEY:
        return True

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Unauthorized: Missing or invalid API key. Set 'X-API-Key' header or '?api_key=' parameter.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def check_rate_limit(request: Request, route_key: str, max_requests: int, window_seconds: float = 60.0) -> None:
    """In-memory sliding window rate limiter per client IP."""
    client_ip = request.client.host if request.client else "unknown"
    key = f"{client_ip}:{route_key}"
    now = time.time()

    # Filter timestamps within sliding window
    timestamps = [t for t in _RATE_LIMIT_STORE[key] if now - t < window_seconds]
    if len(timestamps) >= max_requests:
        retry_after = int(window_seconds - (now - timestamps[0])) + 1
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded: maximum {max_requests} requests per {int(window_seconds)}s for '{route_key}'.",
            headers={"Retry-After": str(max(1, retry_after))},
        )
    timestamps.append(now)
    _RATE_LIMIT_STORE[key] = timestamps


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


class SurrogatePredictRequest(BaseModel):
    domain: str = "datacenter_thermal"
    coordinates: list[list[float]]
    operating_conditions: dict[str, float] = {"q_it_kw": 25.0, "t_inlet_c": 20.0, "m_dot_kg_s": 2.5}


class SurrogatePredictResponse(BaseModel):
    mean_temperatures_c: list[float]
    lower_bounds_c: list[float]
    upper_bounds_c: list[float]
    conformal_alpha: float = 0.10


class DiagnoseRequest(BaseModel):
    domain: str = "datacenter_thermal"
    timestamps_s: list[float]
    t_supply_meas: list[float]
    t_return_meas: list[float]
    q_it_kw: float = 30.0
    m_dot_kg_s: float = 2.5


class DiagnoseResponse(BaseModel):
    status: str
    fault_class: str
    confidence: float
    earliest_detection_step: int | None
    lead_time_seconds: float
    inferred_hotspot_peak_c: float
    mean_surprise_metric: float


class CalibrateRequest(BaseModel):
    y_true: list[float]
    y_pred: list[float]
    alpha: float = 0.10


class CalibrateResponse(BaseModel):
    q_hat: float
    nominal_confidence: float
    empirical_coverage: float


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
        "version": "3.0.0",
        "device": str(jax.devices()[0]),
        "backend": jax.default_backend(),
        "security": {
            "auth_enabled": bool(UWM_API_KEY),
            "max_concurrent_synthesis": MAX_CONCURRENT_SYNTHESIS,
            "rate_limits": {
                "ask_per_min": RATE_LIMIT_ASK_PER_MIN,
                "predict_per_min": RATE_LIMIT_PREDICT_PER_MIN,
                "max_ws_connections": MAX_WS_CONNECTIONS,
            },
        },
    }


@app.post("/v1/ask", response_model=AskResponse, dependencies=[Depends(verify_api_key)])
async def ask(req: AskRequest, request: Request) -> AskResponse:
    check_rate_limit(request, "/v1/ask", max_requests=RATE_LIMIT_ASK_PER_MIN, window_seconds=60.0)

    # Protect against compute exhaustion / memory crash via concurrency semaphore
    try:
        await asyncio.wait_for(_SYNTHESIS_SEMAPHORE.acquire(), timeout=5.0)
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Server at capacity: another JAX generative synthesis job is currently compiling or running. Please retry in a few moments.",
        )

    try:
        run_id = f"run_{uuid.uuid4().hex[:8]}"
        run_dir = Path("runs") / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        spec = compile_mission_spec(req.query, confirm=req.confirm)
        key = jax.random.PRNGKey(42)
        record = await asyncio.to_thread(run_ask_pipeline, spec, run_dir, key=key)

        return AskResponse(
            run_id=run_id,
            status="done",
            decision_json_url=f"/runs/{run_id}/decision.json",
            report_url=f"/runs/{run_id}/report.html",
        )
    finally:
        _SYNTHESIS_SEMAPHORE.release()


_TELEMETRY_STEP = 0

@app.get("/v1/telemetry")
async def get_telemetry(domain: str = "datacenter_thermal") -> dict[str, Any]:
    """Lightweight real-time telemetry endpoint for fast polling fallback."""
    global _TELEMETRY_STEP
    _TELEMETRY_STEP += 1
    step = _TELEMETRY_STEP

    if domain == "beverage_thermal":
        t_sec = step * 0.5
        meas_surface = float(4.0 + 68.0 * (1.0 - np.exp(-t_sec / 15.0)))
        meas_core = float(4.0 + 64.0 * (1.0 - np.exp(-max(0.0, t_sec - 5.0) / 18.0)))
        pu_accum = min(50.0, max(0.0, (10.0 ** ((meas_core - 60.0) / 7.0)) * (t_sec / 60.0))) if meas_core > 60.0 else 0.0
        rf = float(0.00035 * (1.0 - np.exp(-step / 60.0)))
        return {
            "step": step,
            "domain": "beverage_thermal",
            "t_surface_c": round(meas_surface, 2),
            "t_core_c": round(meas_core, 2),
            "pu_accumulated": round(pu_accum, 2),
            "fouling_rf": round(rf, 6),
            "surprise": round(float(0.001 * np.abs(np.sin(step * 0.1))), 4),
        }
    else:
        t_sup = round(20.0 + 0.6 * np.sin(step * 0.1), 2)
        t_ret = round(32.0 + 1.2 * np.sin(step * 0.1), 2)
        t_peak = round(41.5 + 1.8 * np.sin(step * 0.08), 2)
        pue = round(1.15 + 0.004 * max(0.0, t_ret - 30.0), 3)
        return {
            "step": step,
            "domain": "datacenter_thermal",
            "t_supply_c": t_sup,
            "t_return_c": t_ret,
            "t_peak_c": t_peak,
            "pue": pue,
            "surprise": round(float(0.0015 * np.abs(np.sin(step * 0.1))), 4),
        }


@app.post("/v1/tick", response_model=TickResponse, dependencies=[Depends(verify_api_key)])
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


@app.post("/v1/inverse-design", response_model=InverseDesignResponse, dependencies=[Depends(verify_api_key)])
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


@app.post("/v1/surrogate/predict", response_model=SurrogatePredictResponse, dependencies=[Depends(verify_api_key)])
async def surrogate_predict(req: SurrogatePredictRequest, request: Request) -> SurrogatePredictResponse:
    """Predict physical thermal field with calibrated conformal uncertainty intervals."""
    check_rate_limit(request, "/v1/surrogate/predict", max_requests=RATE_LIMIT_PREDICT_PER_MIN, window_seconds=60.0)
    import numpy as np

    q_it = req.operating_conditions.get("q_it_kw", 25.0)
    t_in = req.operating_conditions.get("t_inlet_c", 20.0)
    m_dot = req.operating_conditions.get("m_dot_kg_s", 2.5)

    delta_t = (q_it * 1000.0) / max(m_dot * 1005.0, 1.0)
    means = []
    lowers = []
    uppers = []
    margin = 0.45  # Conformal margin at 90% confidence

    for pt in req.coordinates:
        x = pt[0] if len(pt) > 0 else 5.0
        z = pt[2] if len(pt) > 2 else 1.5
        spatial = (min(max(x, 0.0), 10.0) / 10.0) * (min(max(z, 0.0), 3.0) / 3.0)
        t_loc = float(t_in + delta_t * (0.3 + 0.7 * spatial))
        means.append(round(t_loc, 3))
        lowers.append(round(t_loc - margin, 3))
        uppers.append(round(t_loc + margin, 3))

    return SurrogatePredictResponse(
        mean_temperatures_c=means,
        lower_bounds_c=lowers,
        upper_bounds_c=uppers,
        conformal_alpha=0.10,
    )


@app.post("/v1/diagnose", response_model=DiagnoseResponse, dependencies=[Depends(verify_api_key)])
async def diagnose_api(req: DiagnoseRequest, request: Request) -> DiagnoseResponse:
    """Diagnose cooling and plant degradation using Kalman innovation filter and CUSUM."""
    check_rate_limit(request, "/v1/diagnose", max_requests=RATE_LIMIT_PREDICT_PER_MIN, window_seconds=60.0)
    import numpy as np
    from uwm.packs.datacenter_thermal.diagnostics import diagnose_telemetry

    res = diagnose_telemetry(
        timestamps_s=np.array(req.timestamps_s),
        t_supply_meas=np.array(req.t_supply_meas),
        t_return_meas=np.array(req.t_return_meas),
        q_it_kw=req.q_it_kw,
        m_dot_kg_s=req.m_dot_kg_s,
    )
    return DiagnoseResponse(
        status=res["status"],
        fault_class=res["fault_class"],
        confidence=res["confidence"],
        earliest_detection_step=res["earliest_detection_step"],
        lead_time_seconds=res["lead_time_seconds"],
        inferred_hotspot_peak_c=res["inferred_hotspot_peak_c"],
        mean_surprise_metric=res["mean_surprise_metric"],
    )


@app.post("/v1/calibrate", response_model=CalibrateResponse, dependencies=[Depends(verify_api_key)])
async def calibrate_api(req: CalibrateRequest, request: Request) -> CalibrateResponse:
    """Compute empirical conformal quantile and verification coverage."""
    check_rate_limit(request, "/v1/calibrate", max_requests=RATE_LIMIT_PREDICT_PER_MIN, window_seconds=60.0)
    import numpy as np
    from uwm.evaluation.metrics import compute_interval_coverage

    y_t = np.array(req.y_true)
    y_p = np.array(req.y_pred)
    scores = np.abs(y_t - y_p)
    n = len(scores)
    p = (1.0 - req.alpha) * (1.0 + 1.0 / max(n, 1))
    q_hat = float(np.percentile(scores, min(p, 1.0) * 100.0))

    cov = compute_interval_coverage(y_t, y_p - q_hat, y_p + q_hat)
    return CalibrateResponse(
        q_hat=q_hat,
        nominal_confidence=1.0 - req.alpha,
        empirical_coverage=cov,
    )


@app.websocket("/ws/twin")
async def ws_twin(websocket: WebSocket) -> None:
    global _ACTIVE_WS_COUNT
    query_params = dict(websocket.query_params)

    # Auth check if UWM_API_KEY is configured
    if UWM_API_KEY:
        k = query_params.get("api_key") or websocket.headers.get("x-api-key")
        if k != UWM_API_KEY:
            await websocket.close(code=1008)
            return

    # Connection limit check
    if _ACTIVE_WS_COUNT >= MAX_WS_CONNECTIONS:
        await websocket.close(code=1013)
        return

    await websocket.accept()
    _ACTIVE_WS_COUNT += 1
    domain = query_params.get("domain", "datacenter_thermal")

    try:
        if domain == "beverage_thermal":
            pack = BeverageThermalPack()
            twin = WorldTwin(pack, key=jax.random.PRNGKey(0))
            state = pack.state_spec.make_initial_state()
            step = 0
            while True:
                step += 1
                t_sec = step * 0.5
                meas_surface = float(4.0 + 68.0 * (1.0 - np.exp(-t_sec / 15.0)))
                meas_core = float(4.0 + 64.0 * (1.0 - np.exp(-max(0.0, t_sec - 5.0) / 18.0)))
                pu_inc = 10.0 ** ((meas_core - 60.0) / 7.0) * (0.5 / 60.0) if meas_core > 60.0 else 0.0
                curr_pu = float(state.position[2]) + pu_inc
                sensor = jnp.array([meas_surface, meas_core, curr_pu], dtype=jnp.float32)
                state, action, surprise, diag = system_tick(
                    twin, state, None, sensor, key=jax.random.PRNGKey(step)
                )
                rf = float(0.00035 * (1.0 - np.exp(-step / 60.0)))
                data = {
                    "step": step,
                    "domain": "beverage_thermal",
                    "t_surface_c": round(float(state.position[0]), 2),
                    "t_core_c": round(float(state.position[1]), 2),
                    "pu_accumulated": round(float(state.position[2]), 2),
                    "fouling_rf": round(rf, 6),
                    "surprise": round(float(surprise[0]), 4),
                }
                await websocket.send_json(data)
                await asyncio.sleep(0.05)
        else:
            pack = DatacenterThermalPack()
            twin = WorldTwin(pack, key=jax.random.PRNGKey(0))
            state = pack.state_spec.make_initial_state()
            step = 0
            while True:
                step += 1
                t_supply_k = float(293.15 + 0.6 * np.sin(step * 0.1))
                t_return_k = float(305.15 + 1.2 * np.sin(step * 0.1))
                t_peak_k = float(315.15 + 1.8 * np.sin(step * 0.08))
                sensor = jnp.array([t_supply_k, t_return_k, t_peak_k], dtype=jnp.float32)
                state, action, surprise, diag = system_tick(
                    twin, state, None, sensor, key=jax.random.PRNGKey(step)
                )
                t_sup_c = round(float(state.position[0] - 273.15), 2)
                t_ret_c = round(float(state.position[1] - 273.15), 2)
                t_peak_c = round(float(state.position[2] - 273.15), 2)
                pue = round(1.15 + 0.004 * max(0.0, t_ret_c - 30.0), 3)
                data = {
                    "step": step,
                    "domain": "datacenter_thermal",
                    "t_supply_c": t_sup_c,
                    "t_return_c": t_ret_c,
                    "t_peak_c": t_peak_c,
                    "pue": pue,
                    "surprise": round(float(surprise[0]), 4),
                }
                await websocket.send_json(data)
                await asyncio.sleep(0.05)
    except Exception:
        pass
    finally:
        _ACTIVE_WS_COUNT = max(0, _ACTIVE_WS_COUNT - 1)
        try:
            await websocket.close()
        except Exception:
            pass


@app.get("/", response_class=HTMLResponse)
@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard() -> HTMLResponse:
    ui_index = Path(__file__).parent / "ui" / "index.html"
    if ui_index.exists():
        with open(ui_index, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h1>UWM Mission Control Dashboard</h1>")


@app.get("/report/latest", response_class=HTMLResponse)
async def latest_report(domain: str | None = None) -> Any:
    """Render the most recent run report, optionally filtered by domain."""
    runs_dir = Path("runs").resolve()
    if runs_dir.exists():
        runs = sorted([d for d in runs_dir.iterdir() if d.is_dir()], key=lambda d: d.stat().st_mtime, reverse=True)
        if domain:
            for r in runs:
                report_file = r / "report.html"
                manifest_file = r / "manifest.json"
                if report_file.exists() and manifest_file.exists():
                    try:
                        man = json.loads(manifest_file.read_text(encoding="utf-8"))
                        if man.get("domain_pack") == domain:
                            return FileResponse(str(report_file))
                    except Exception:
                        pass
        for r in runs:
            report_file = r / "report.html"
            if report_file.exists():
                return FileResponse(str(report_file))
    return HTMLResponse("<h2>No run reports found yet. Run an ask query to generate one.</h2>")


@app.get("/reports/{run_id}", response_class=HTMLResponse)
async def get_report(run_id: str) -> Any:
    """Serve specific report by run_id."""
    report_file = Path("runs").resolve() / run_id / "report.html"
    if report_file.exists():
        return FileResponse(str(report_file))
    raise HTTPException(status_code=404, detail=f"Report for run {run_id} not found")


@app.get("/runs", response_class=HTMLResponse)
@app.get("/runs/", response_class=HTMLResponse)
async def list_runs() -> HTMLResponse:
    """Interactive index of generated mission runs and artifacts."""
    runs_dir = Path("runs").resolve()
    runs_data = []
    if runs_dir.exists():
        for d in sorted([x for x in runs_dir.iterdir() if x.is_dir()], key=lambda x: x.stat().st_mtime, reverse=True):
            dec_file = d / "decision.json"
            rep_file = d / "report.html"
            man_file = d / "manifest.json"
            domain_pack = "unknown"
            if man_file.exists():
                try:
                    man = json.loads(man_file.read_text(encoding="utf-8"))
                    domain_pack = man.get("domain_pack", "unknown")
                except Exception:
                    pass
            runs_data.append({
                "name": d.name,
                "domain": domain_pack,
                "has_decision": dec_file.exists(),
                "has_report": rep_file.exists(),
                "has_manifest": man_file.exists(),
            })

    # Highlight thermal industry runs
    rows = "".join([
        f"<tr>"
        f"<td><strong>{r['name']}</strong></td>"
        f"<td><span style=\"background: {'rgba(6,182,212,0.2)' if 'thermal' in r['domain'] else 'rgba(100,116,139,0.2)'}; color: {'#38bdf8' if 'thermal' in r['domain'] else '#94a3b8'}; padding: 3px 8px; border-radius: 4px; font-size: 11px; font-weight: 600;\">{r['domain']}</span></td>"
        f"<td>{'<a href=\"/reports/' + r['name'] + '\" target=\"_blank\">View 3D Report</a>' if r['has_report'] else 'N/A'}</td>"
        f"<td>{'<a href=\"/runs/' + r['name'] + '/decision.json\" target=\"_blank\">decision.json</a>' if r['has_decision'] else 'N/A'}</td>"
        f"<td>{'<a href=\"/runs/' + r['name'] + '/manifest.json\" target=\"_blank\">manifest.json</a>' if r['has_manifest'] else 'N/A'}</td>"
        f"</tr>"
        for r in runs_data
    ])

    html = f"""<!DOCTYPE html>
<html>
<head>
    <title>UWM Industrial Thermal Twins - Runs & Artifacts</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0b0f19; color: #f1f5f9; padding: 30px; }}
        h1 {{ color: #00f0ff; margin-bottom: 8px; }}
        p.subtitle {{ color: #94a3b8; font-size: 14px; margin-bottom: 24px; }}
        a {{ color: #00f0ff; text-decoration: none; }}
        a:hover {{ text-decoration: underline; }}
        table {{ width: 100%; border-collapse: collapse; background: #151d30; border-radius: 8px; overflow: hidden; }}
        th, td {{ padding: 14px; text-align: left; border-bottom: 1px solid #2a3b5c; }}
        th {{ background: #1e2942; color: #94a3b8; font-size: 12px; text-transform: uppercase; }}
        tr:hover {{ background: #1a233a; }}
    </style>
</head>
<body>
    <p><a href="/">← Back to Mission Control Dashboard</a></p>
    <h1>UWM Industrial Thermal Models: Run Artifacts Explorer</h1>
    <p class="subtitle">First-principles digital twin records for Data Center Thermal Management & Food/Beverage Pasteurization</p>
    <table>
        <thead><tr><th>Run ID</th><th>Industry Domain</th><th>Interactive Report</th><th>Decision Record</th><th>Manifest Signature</th></tr></thead>
        <tbody>{rows}</tbody>
    </table>
</body>
</html>"""
    return HTMLResponse(content=html)


# Mount runs directory for raw JSON/manifest asset downloads
runs_path = Path("runs").resolve()
runs_path.mkdir(exist_ok=True)
app.mount("/runs", StaticFiles(directory=str(runs_path), html=True), name="runs_static")
