# UWM v3 Client Pilot & Deployment Guide

> Universal World Model (UWM) & Generative Design Twin: Thermal PINN & Hidden-State Inference  
> Deployment Mode: On-Premises Bare Metal or VPC Air-Gapped Container

---

## 1. Overview & Data Schema

UWM accepts live plant telemetry or historical batches via standard CSV or Apache Parquet formats.

### 1.1 Datacenter Thermal Telemetry Schema

| Column Name | Type | Unit | Description | Required |
|---|---|---|---|---|
| `timestamp_s` | `float64` | seconds / epoch | Monotonic sensor clock | Yes |
| `t_supply_c` | `float32` | $^\circ\text{C}$ | Chilled water or CRAH supply air temperature | Yes |
| `t_return_c` | `float32` | $^\circ\text{C}$ | CRAH return air or chilled water return | Yes |
| `p_chiller_kw` | `float32` | $\text{kW}$ | Chiller plant electric power | Optional |
| `m_dot_kg_s` | `float32` | $\text{kg/s}$ | Air or coolant mass flow rate | Optional (default: 2.5) |
| `q_it_kw` | `float32` | $\text{kW}$ | Total IT thermal dissipation | Optional (default: 30.0) |

### 1.2 Beverage Pasteurization & Heat Exchanger Schema

| Column Name | Type | Unit | Description | Required |
|---|---|---|---|---|
| `time_hours` | `float64` | hours | Cumulative operating elapsed time | Yes |
| `t_hot_in_c` | `float32` | $^\circ\text{C}$ | Heating medium inlet temperature | Yes |
| `t_hot_out_c` | `float32` | $^\circ\text{C}$ | Heating medium outlet temperature | Yes |
| `t_cold_in_c` | `float32` | $^\circ\text{C}$ | Product inlet temperature | Yes |
| `t_cold_out_c` | `float32` | $^\circ\text{C}$ | Product outlet temperature | Yes |
| `line_speed_m_min` | `float32` | $\text{m/min}$ | Tunnel belt or conveyor speed | Optional |

---

## 2. Sensor Mapping Checklist

Before launching the Kalman observer or surrogate inference:
1. **Physical Tag Identification:** Map plant SCADA / PLC tags to standardized UWM fields (`t_supply_c`, `t_return_c`).
2. **Sampling Rate Verification:** 10-second to 60-second telemetry is recommended for L5 filter convergence.
3. **Sensor Range & Quality Check:** Ensure temperature sensors read between $5.0\,^\circ\text{C}$ and $95.0\,^\circ\text{C}$.
4. **Data Calibration Baseline:** Run `uwm calibrate` on at least 24 hours of verified fault-free operations to lock the CUSUM drift allowance $\delta$ and conformal non-conformity threshold $q_{\hat{\alpha}}$.

---

## 3. On-Premises & VPC Docker Deployment

### 3.1 Single-Node Launch via Docker Compose

```bash
docker compose up -d
```

Services exposed:
- **UWM API & Mission Dashboard:** `http://localhost:8000`
- **MLflow Tracking & Metric UI:** `http://localhost:5000`

### 3.2 CLI Commands in Production

```bash
# 1. Ingest telemetry dataset
docker compose exec uwm-api uwm fetch-data --track datacenter

# 2. Run sequential hidden-state diagnosis
docker compose exec uwm-api uwm diagnose --pack datacenter_thermal --telemetry data/datacenter/lbnl_chiller_telemetry.csv

# 3. Trigger Pareto-optimal setpoint design
docker compose exec uwm-api uwm ask "design datacenter cooling setpoints for 35 kW IT load under ASHRAE A1 limits"
```

---

## 4. How to Ingest Client Real Line Data

1. Place client telemetry in `data/client/<plant_id>.csv`.
2. Run validation check:
   ```bash
   uwm diagnose --pack datacenter_thermal --telemetry data/client/<plant_id>.csv
   ```
3. The L5 Kalman observer calculates real-time normalized innovations. If persistent drift exceeds the CUSUM threshold $h=4.5$, an advisory alert is flagged with estimated lead time and root-cause classification.
