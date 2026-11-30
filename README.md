---
language:
- en
license: mit
library_name: jax
tags:
- sciml
- digital-twin
- pinn
- equinox
- physics-informed
- thermal-management
- cfd
pipeline_tag: feature-extraction
---

# Universal World Model (UWM) - Industrial Digital Twin

An enterprise scientific machine learning (SciML) world model and generative design twin built in Python with JAX, Equinox, and Diffrax.

Designed for sub-5ms latency edge inference, Physics-Informed Neural Networks (PINNs), conformal uncertainty quantification, and real-time SCADA telemetry assimilation.

---

## Key Capabilities

- **Pure SciML Runtime**: High-throughput physics evaluations executed on CPU or GPU without external cloud LLM dependencies.
- **Data Center Thermal Management (Track 1)**: 3D conjugate heat transfer, CRAH airflow velocity fields, and real-time ASHRAE A1 boundary compliance.
- **Beverage Pasteurization & PHE (Track 2)**: 2D transient thermal conduction, Kern-Seaton fouling kinetics ($R_f$), and bio-sterility lethality ($PU$) tracking.
- **Conformal Uncertainty Quantification**: Calibrated prediction intervals delivering provable 90% coverage guarantees.
- **Real-Time Physics Streaming**: 20 Hz WebSocket streams with live interactive 3D Plotly rendering and rolling strip charts.
- **Enterprise Security**: Built-in API key authorization, concurrency semaphores, and IP-based rate limiting.

---

## Architecture Overview

```
                      +-----------------------------+
                      |   Natural Language Prompt   |
                      +--------------+--------------+
                                     |
                                     v
                      +-----------------------------+
                      |  Mission Spec Parser (L8)   |
                      +--------------+--------------+
                                     |
                                     v
                      +-----------------------------+
                      | Latent Diffusion Sampling   |
                      |   + Physics Tweedie Guidance|
                      +--------------+--------------+
                                     |
                                     v
                      +-----------------------------+
                      | Hamiltonian UDE Verification|
                      |   + Conformal UQ Engine     |
                      +--------------+--------------+
                                     |
                                     v
                      +-----------------------------+
                      | Real-Time Digital Twin UI   |
                      |  - 3D Visual Twin (Plotly)  |
                      |  - 20 Hz SCADA Strip Chart  |
                      |  - Executive ROI Summary    |
                      +-----------------------------+
```

---

## Quickstart

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/Raja1802/uwm-digital-twin.git
cd uwm-digital-twin

# Install with API and visualization dependencies (quotes required in zsh/PowerShell)
pip install -e ".[all]"
```

### 2. Launch the Mission Control Server

```bash
python -m uwm serve --host 127.0.0.1 --port 8000
```

Open your browser to `http://127.0.0.1:8000` to interact with the 3D twin, execute design loops, and inspect telemetry.

### 3. CLI Usage

```bash
# Run a generative thermal design loop
uwm ask "design datacenter cooling setpoints for 35 kW IT load under ASHRAE A1 limits"
```

---

## Production Security & Deployment

Configure environment variables for public deployment:

| Variable | Description | Default |
| :--- | :--- | :--- |
| `UWM_API_KEY` | Secret token for endpoint protection | None (Open/Dev mode) |
| `UWM_MAX_CONCURRENT_SYNTHESIS` | Max simultaneous JAX design loops | `1` |
| `UWM_RATE_LIMIT_ASK` | Maximum `/v1/ask` calls per minute per IP | `10` |
| `UWM_RATE_LIMIT_PREDICT` | Maximum surrogate predictions per minute | `120` |
| `UWM_MAX_WS_CONNECTIONS` | Active WebSocket limit | `50` |
| `UWM_CORS_ORIGINS` | Allowed CORS origins (comma-separated) | `*` |

---

## Deployment Targets

- **Docker Compose**: `docker compose -f deploy/docker-compose.prod.yml up -d`
- **Kubernetes**: `kubectl apply -f deploy/k8s/`
- **Hugging Face Spaces**: Docker-based space templates located in `deploy/hf_spaces/`
- **Reverse Proxy**: Ready-to-use configurations in `deploy/Caddyfile` and `deploy/nginx.conf`
