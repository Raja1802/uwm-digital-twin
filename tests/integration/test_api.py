from __future__ import annotations

from fastapi.testclient import TestClient
from uwm.engine.api import app


def test_api_routes():
    client = TestClient(app)

    # 1. Health check
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"

    # 2. Tick endpoint
    res_tick = client.post("/v1/tick", json={
        "run_id": "api_test_twin",
        "noisy_sensor": [0.0, 0.0, 300.0],
    })
    assert res_tick.status_code == 200
    data = res_tick.json()
    assert "position" in data["state"]
    assert "surprise" in data

    # 3. Dashboard
    res_dash = client.get("/dashboard")
    assert res_dash.status_code == 200
    assert "Telemetry Dashboard" in res_dash.text
