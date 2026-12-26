FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    LLM_BACKEND=off \
    CFPB_DB_PATH=/app/data/cfpb.duckdb

WORKDIR /app

# Install runtime dependencies (no raw data or secrets in image)
RUN pip install --no-cache-dir \
    fastapi==0.139.2 \
    uvicorn==0.51.0 \
    pydantic==2.13.4 \
    scikit-learn==1.9.0 \
    scipy==1.18.0 \
    numpy==2.4.4 \
    pandas==2.3.3 \
    joblib==1.5.3 \
    pyyaml==6.0.3 \
    duckdb==2.0.1 \
    boto3==1.45.8 \
    python-dotenv==1.2.4 \
    streamlit==1.65.0

COPY src/ /app/src/
COPY agent/ /app/agent/
COPY app/ /app/app/
COPY configs/ /app/configs/
COPY models/ /app/models/
# data/raw, data/interim, data/processed are excluded by .dockerignore; ships cfpb.duckdb if prebuilt
COPY data/ /app/data/

# Non-root user for container security
RUN useradd --create-home --shell /bin/bash appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health'); urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health')" || exit 1

# Optionally fetch cfpb.duckdb from S3 via env-injected AWS credentials, then run FastAPI + Streamlit
CMD ["sh", "-c", "python -c \"import os, pathlib, boto3; uri = os.getenv('CFPB_DB_S3_URI', '').strip(); db = pathlib.Path(os.getenv('CFPB_DB_PATH', '/app/data/cfpb.duckdb')); uri and not db.exists() and (lambda b, k: (db.parent.mkdir(parents=True, exist_ok=True), boto3.client('s3').download_file(b, k, str(db))))(*uri.removeprefix('s3://').split('/', 1))\"; uvicorn app.api:app --host 0.0.0.0 --port 8000 & streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true & wait"]
