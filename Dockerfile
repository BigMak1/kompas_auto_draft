# syntax=docker/dockerfile:1
# linux/amd64 обязателен, так как cadquery-ocp публикует Linux-wheels под manylinux_x86_64.
FROM --platform=linux/amd64 python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_CACHE_DIR=/tmp/uv-cache

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglu1-mesa \
    libxrender1 \
    libxmu6 \
    libxi6 \
    libfontconfig1 \
    libexpat1 \
    libx11-6 \
    libxext6 \
    libsm6 \
    libice6 \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir "uv>=0.6,<1"

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project && rm -rf /tmp/uv-cache

COPY src ./src
COPY prompts ./prompts
COPY configs ./configs
COPY data/manifest.json ./data/manifest.json
COPY data/input ./data/input
COPY runs/01-drawing-passport-val-all-r3/03_passport_only ./runs/01-drawing-passport-val-all-r3/03_passport_only
COPY runs/01-drawing-passport-dev-all-r1/03_passport_only ./runs/01-drawing-passport-dev-all-r1/03_passport_only

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/logs/service_jobs /app/mlflow/artifacts \
    && chown -R appuser:appuser /app/logs /app/mlflow

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["curl", "-fsS", "http://127.0.0.1:8000/health"]

CMD ["uv", "run", "--no-sync", "python", "-m", "src.service", "--host", "0.0.0.0", "--port", "8000"]
