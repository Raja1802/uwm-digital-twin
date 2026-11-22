# Multi-stage Dockerfile for UWM v3 Thermal PINN & SciML Runtime
# Variant 1: CPU (default)
FROM python:3.12-slim AS uwm-cpu

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src/ src/
COPY scripts/ scripts/
COPY configs/ configs/
COPY docs/ docs/

RUN pip install --no-cache-dir -e ".[api,viz]" \
    && pip install --no-cache-dir lightgbm mlflow hydra-core meshio pyvista

EXPOSE 8000 5000
ENTRYPOINT ["uwm"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]

# Variant 2: CUDA GPU accelerated
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04 AS uwm-cuda

WORKDIR /app
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-dev \
    python3-pip \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src/ src/
COPY scripts/ scripts/
COPY configs/ configs/
COPY docs/ docs/

RUN pip install --no-cache-dir -U pip \
    && pip install --no-cache-dir -e ".[api,viz]" \
    && pip install --no-cache-dir --upgrade "jax[cuda12]" \
    && pip install --no-cache-dir lightgbm mlflow hydra-core meshio pyvista

EXPOSE 8000 5000
ENTRYPOINT ["uwm"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
