FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860

WORKDIR /app

# Install native build tools required for packages that compile C extensions
# during installation (for example sentence-transformers dependencies).
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install runtime Python dependencies only.
COPY requirements.txt .
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY api ./api
COPY configs ./configs
COPY generation ./generation
COPY ingestion ./ingestion
COPY retrieval ./retrieval
COPY README.md ./README.md

# Directories the app writes to at runtime if they don't already exist
# (document_store.py also creates these, this just makes intent explicit).
RUN mkdir -p data/workspaces

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health/live', timeout=3)" || exit 1

# Keep exactly one worker: workspace state and rebuild locks are process-local.
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
