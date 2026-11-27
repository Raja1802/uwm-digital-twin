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
    assert "Universal World Model" in res_dash.text

    # 4. Surrogate predict endpoint
    res_surr = client.post("/v1/surrogate/predict", json={
        "coordinates": [[5.0, 3.0, 1.5, 0.0]],
        "operating_conditions": {"q_it_kw": 25.0, "t_inlet_c": 20.0, "m_dot_kg_s": 2.5},
    })
    assert res_surr.status_code == 200
    d_surr = res_surr.json()
    assert len(d_surr["mean_temperatures_c"]) == 1
    assert d_surr["mean_temperatures_c"][0] > 20.0

    # 5. Telemetry diagnose endpoint
    res_diag = client.post("/v1/diagnose", json={
        "timestamps_s": [0.0, 60.0, 120.0, 180.0, 240.0],
        "t_supply_meas": [20.0, 20.1, 20.0, 20.2, 20.1],
        "t_return_meas": [32.0, 32.2, 32.5, 33.0, 34.0],
        "q_it_kw": 30.0,
        "m_dot_kg_s": 2.5,
    })
    assert res_diag.status_code == 200
    d_diag = res_diag.json()
    assert "status" in d_diag
    assert "confidence" in d_diag

    # 6. Conformal calibrate endpoint
    res_cal = client.post("/v1/calibrate", json={
        "y_true": [25.0, 28.0, 31.0, 35.0, 40.0],
        "y_pred": [25.2, 27.9, 31.3, 34.8, 39.5],
        "alpha": 0.10,
    })
    assert res_cal.status_code == 200
    d_cal = res_cal.json()
    assert d_cal["q_hat"] > 0.0
    assert d_cal["empirical_coverage"] >= 0.80
