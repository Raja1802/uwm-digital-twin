# UWM v3 Enterprise Production & Client Deployment Guide

> Universal World Model (UWM) & Generative Design Twin: Version 3.0.0  
> Packaging: Python Wheel (`.whl`), Source Distribution (`.tar.gz`), Multi-Stage OCI Container Images

---

## 1. Packaged Artifacts

The system is packaged under the standard Python packaging ecosystem (`pyproject.toml`, PEP 517/621):

- **Wheel Package**: `dist/uwm-3.0.0-py3-none-any.whl` (121.3 KB)
- **Source Distribution**: `dist/uwm-3.0.0.tar.gz` (154.6 KB)
- **Trained SciML Model**: `models/pinn_surrogate.eqx` (86.0 KB)
- **Container Targets**:
  - `uwm-cpu:3.0.0`: Optimized for Intel Xeon / AMD EPYC / Apple Silicon bare metal.
  - `uwm-cuda:3.0.0`: Optimized for NVIDIA A100 / H100 / L40S GPU acceleration with TensorRT/JAX CUDA.

---

## 2. Deployment Architectures

```
                     [ Enterprise Client / SCADA ]
                                  │
                                  ▼
                     [ API Gateway / Ingress ]
                     (TLS Termination, Auth)
                                  │
          ┌───────────────────────┴───────────────────────┐
          ▼                                               ▼
[ Pod 1: UWM API Server ]                       [ Pod 2: UWM API Server ]
  - 100 Hz Twin Simulator                         - 100 Hz Twin Simulator
  - Thermal PINN Surrogate                        - Thermal PINN Surrogate
  - L5 Kalman Innovation Filter                   - L5 Kalman Innovation Filter
  - DBTA Generative Design                        - DBTA Generative Design
          │                                               │
          └───────────────────────┬───────────────────────┘
                                  ▼
            [ Shared Storage / PersistentVolumeClaim ]
              ├── runs/         (Auditable Decision Records)
              ├── models/       (Serialized Equinox Checkpoints)
              └── mlflow.db     (Provenance & Experiment Tracking)
```

---

## 3. Option A: Kubernetes Production Deployment

### Prerequisites:
- Kubernetes Cluster 1.28+ (AWS EKS, GCP GKE, Azure AKS, or on-prem OpenShift / Rancher).
- `kubectl` configured.

### Step 1: Create Namespace and Storage
```bash
kubectl create namespace uwm-production
kubectl apply -f deploy/k8s/pvc.yaml
```

### Step 2: Deploy Pods & Services
```bash
kubectl apply -f deploy/k8s/deployment.yaml
kubectl apply -f deploy/k8s/service.yaml
```

### Step 3: Verify Health Probes
```bash
kubectl get pods -n uwm-production
# Check /health endpoint
kubectl exec -it -n uwm-production deploy/uwm-api -- curl -s http://localhost:8000/health
```

Expected response:
```json
{"status":"ok","device":"TFRT_CPU_0","backend":"cpu"}
```

---

## 4. Option B: Air-Gapped VPC On-Premises Installation

For defense, pharmaceutical, manufacturing, or financial clients with air-gapped networks and strict egress prevention:

### Step 1: Transfer Wheel & Dependencies to Client Host
Copy `dist/uwm-3.0.0-py3-none-any.whl` and vendored dependency wheels to the target server via secure jump box / USB / internal artifact repository (JFrog Artifactory, Sonatype Nexus).

### Step 2: Offline Wheel Installation
```bash
python -m venv /opt/uwm-runtime
source /opt/uwm-runtime/bin/activate
pip install --no-index --find-links=/path/to/wheels uwm-3.0.0-py3-none-any.whl[all]
```

### Step 3: Configure Systemd Service
Create `/etc/systemd/system/uwm.service`:
```ini
[Unit]
Description=UWM Enterprise Physics Engine & Twin Server
After=network.target

[Service]
Type=simple
User=uwm
Group=uwm
WorkingDirectory=/opt/uwm
ExecStart=/opt/uwm-runtime/bin/uwm serve --host 127.0.0.1 --port 8000
Restart=always
RestartSec=5
Environment=JAX_ENABLE_X64=1
Environment=MLFLOW_TRACKING_URI=sqlite:////opt/uwm/storage/mlflow.db

[Install]
WantedBy=multi-user.target
```

```bash
systemctl daemon-reload
systemctl enable --now uwm
```

---

## 5. Option C: Docker Compose Multi-Container Stack

For single-node workstations, on-prem industrial PCs, or edge gateways:

```bash
# Build multi-stage image and launch UWM + MLflow
docker compose up -d --build
```

Access:
- **Mission Control Web UI:** `http://localhost:8000`
- **REST & WebSocket API:** `http://localhost:8000/v1/`
- **MLflow Tracking UI:** `http://localhost:5000`

---

## 6. Enterprise Security & Governance Checklist

1. **Zero Cloud LLM Egress:** All computations are mathematical, physical, and SciML models compiled via JAX XLA. No prompts, telemetry, or trade secrets ever leave the client perimeter.
2. **Deterministic Data Provenance:** Every run logs Git commit SHA, dataset SHA-256 checksums, and physical unit validations.
3. **Layer 1 Gatekeeper:** Recommended setpoints pass the invariant safety validator before actuation advice is presented.
4. **Physical Sanity Enforcement:** Temperature, pressure, and mass flow variables are verified using `pint` physical unit quantities with strict boundary clamping.
