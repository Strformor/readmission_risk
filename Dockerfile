# API image: FastAPI scoring + multi-agent care-coordination service.
FROM python:3.11-slim

WORKDIR /app

# libgomp1 is required by xgboost's prebuilt wheel.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src

# Bake the prebuilt model + DuckDB into the image so the service is self-contained
# on a managed host (no bind mount). CSVs/zip stay out via .dockerignore.
# (Locally, docker-compose bind-mounts ./data over this -- that's fine.)
COPY data/diabetes.duckdb data/model.joblib ./data/

EXPOSE 8000

# Render and most PaaS inject $PORT; default to 8000 for local/compose. Shell
# form so the variable expands.
HEALTHCHECK --interval=10s --timeout=5s --retries=6 --start-period=40s \
    CMD curl -fs http://localhost:${PORT:-8000}/health || exit 1

CMD uvicorn src.scoring.app:app --host 0.0.0.0 --port ${PORT:-8000}
