FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src/ src/
COPY scripts/ scripts/
COPY docs/ docs/

RUN pip install --no-cache-dir -e ".[api,viz]"

EXPOSE 8000

ENTRYPOINT ["uwm"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
