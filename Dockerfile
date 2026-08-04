FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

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
RUN mkdir -p data/raw/uploads data/processed/app_state data/processed/runs

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)" || exit 1

# --workers is pinned to 1: the app keeps its vector index, document registry,
# and index-rebuild lock in process memory. Multiple workers would each hold
# their own separate copy and go out of sync (uploads in worker A wouldn't be
# visible to a query hitting worker B). Don't raise this until the
# restructure moves that state into SQLite (see roadmap doc, phase 3).
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
