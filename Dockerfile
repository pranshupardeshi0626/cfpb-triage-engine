FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    LOG_RAW_TEXT=false

WORKDIR /app

# Install lightweight runtime dependencies needed for inference serving
RUN pip install --no-cache-dir \
    fastapi==0.139.2 \
    uvicorn==0.51.0 \
    pydantic==2.13.4 \
    scikit-learn==1.9.0 \
    scipy==1.18.0 \
    numpy==2.4.4 \
    joblib==1.5.3 \
    pyyaml==6.0.3 \
    python-dotenv==1.1.0

COPY src/ /app/src/
COPY configs/ /app/configs/
COPY models/ /app/models/

# Run as a non-root user for container security
RUN useradd --create-home --shell /bin/bash appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "complaints.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
