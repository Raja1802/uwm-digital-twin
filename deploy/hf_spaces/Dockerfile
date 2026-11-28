FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    JAX_PLATFORMS=cpu

# Create non-root user matching Hugging Face Space standard (UID 1000)
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

WORKDIR /home/user/app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY --chown=user:user pyproject.toml README.md ./
COPY --chown=user:user src/ ./src/

USER user

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --user ".[api,viz,thermal]"

RUN mkdir -p runs models

EXPOSE 8000

CMD ["python", "-m", "uwm", "serve", "--host", "0.0.0.0", "--port", "8000"]
