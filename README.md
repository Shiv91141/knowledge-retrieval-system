# Knowledge Retrieval System

A comprehensive system for document ingestion, dense/hybrid vector retrieval, and answer generation.

## Demo

[Watch the demo video](https://drive.google.com/file/d/113v7MG9ocW4sAmCLCaaGzPAS6uKReiAV/view)

## Features

- **Document Ingestion**: Load and process PDFs, markdown, and text files
- **Dense Retrieval**: FAISS-based similarity search with sentence embeddings
- **Reranking**: Optional cross-encoder reranking
- **Answer Generation**: RAG with OpenAI LLM support and local fallback
- **FastAPI Server**: REST API for querying and document management

## Project Structure

```
├── api/                     # FastAPI application, workspace management, and UI
├── configs/                 # Static runtime and model configuration
├── data/workspaces/         # Runtime-only visitor workspaces (not committed)
├── generation/              # Answer generation
├── ingestion/               # Document loading, chunking, and index building
├── retrieval/                # Vector and lexical retrieval
├── tests/                    # Focused automated tests
├── evaluation/, experiments/ # Offline evaluation and research artifacts
├── .env.example              # Local configuration template (no secrets)
├── docker-compose.yml        # Local container development configuration
├── Dockerfile                # Single-worker deployment image
└── requirements.txt          # Runtime dependencies
```

## Prerequisites

- Python 3.11
- Docker and Docker Compose for container deployment
- `OPENAI_API_KEY` if using OpenAI-based answer generation

## Install Runtime Dependencies

```powershell
pip install -r requirements.txt
```

## Local Run

Start the API from source:

```powershell
$env:WORKSPACE_COOKIE_SECURE = "false"
python -m api.app
```

Then open `http://localhost:8000/`.

The interactive API docs are available at `http://localhost:8000/docs`.

## Docker Run

Create a local environment file and start the service:

```powershell
Copy-Item .env.example .env
docker compose up -d --build
```

The app is available at `http://localhost:8000/`. Compose maps host port `8000` to container port `7860`.

Stop the service:

```powershell
docker compose down
```

### Docker Notes

- The service exposes port `8000`.
- A named Docker volume stores temporary workspace files; the API clears them on startup.
- The image uses exactly one Uvicorn worker because workspace and rebuild state is held in-process.
- Each visitor gets an isolated workspace identified by an HttpOnly cookie. Workspaces are removed after one hour of inactivity or when the service restarts.
- The container listens on port `7860`, as required by Hugging Face Docker Spaces.
- Production cookie settings default to `Secure` and `SameSite=None`. Local Compose defaults to `WORKSPACE_COOKIE_SECURE=false` (`SameSite=Lax`) for HTTP.
- Configure deployment secrets (such as `OPENAI_API_KEY`) through the hosting provider, not in source control.
- Workspace limits can be configured with `WORKSPACE_MAX_ACTIVE`, `WORKSPACE_MAX_DOCUMENTS`, `WORKSPACE_MAX_SOURCE_BYTES`, `WORKSPACE_MAX_INDEX_BYTES`, `WORKSPACE_MAX_REQUESTS_PER_IP_PER_MINUTE`, `WORKSPACE_MAX_CREATIONS_PER_IP`, `WORKSPACE_MAX_CONCURRENT_REBUILDS`, and `WORKSPACE_TTL_SECONDS`.
- `TRUSTED_PROXY_HOPS` defaults to `0`, which ignores `X-Forwarded-For`. After deployment, verify proxy behavior by sending a deliberately fake `X-Forwarded-For` value and checking the observed client-IP limiting behavior; do not assume Hugging Face proxy settings.

### Hugging Face Spaces Deployment

Create a Docker Space from this repository. The root `Dockerfile` exposes port `7860`; set required secrets and environment variables in the Space settings:

- Set `WORKSPACE_COOKIE_SECURE=true` for the HTTPS Space URL.
- Add `OPENAI_API_KEY` only if using OpenAI generation.
- Keep `TRUSTED_PROXY_HOPS=0` until the Space's forwarding behavior has been verified.
- Open the direct `https://<space-name>.hf.space` URL. Embedded/iframe use is best effort because browsers may block third-party cookies.

The API uses in-memory workspace coordination and must run with one worker. Do not scale multiple replicas unless workspace state and locks are moved to shared storage.

## Workspace Index Workflow

The API does not read the global `data/raw` corpus. Documents and index artifacts belong to each visitor's temporary workspace. Rebuild that workspace's index through:

- `POST /index/rebuild`
- `GET /index/status`

If `POST /query` returns `503`, check the workspace's index status before retrying.

## Useful API Endpoints

- `GET /health`
- `GET /health/live` (process liveness check used by the container)
- `GET /documents`
- `POST /documents/upload`
- `POST /documents/import/github`
- `DELETE /documents/{document_id}`
- `POST /index/rebuild`
- `GET /index/status`
- `POST /query`

## Evaluation Commands

Generate retrieval runs:

```powershell
python -m evaluation.generate_runs --queries evaluation/queries.json --output-dir evaluation --top-k 10
```

Evaluate generated runs:

```powershell
python -m evaluation.evaluate --qrels evaluation/qrels.txt --run-dir evaluation --output experiments/reports/trec_eval_report.json
```

## Notes

- `OPENAI_API_KEY` is optional at runtime; without it, the service returns a local summary fallback instead of calling OpenAI.
- Generated data and evaluation artifacts are excluded from git tracking by `.gitignore`.
- For production, validate environment variables and persistent volume configuration before deployment.

