# Knowledge Retrieval System

A comprehensive system for document ingestion, dense/hybrid vector retrieval, and answer generation.

## Features

- **Document Ingestion**: Load and process PDFs, markdown, and text files
- **Dense Retrieval**: FAISS-based similarity search with sentence embeddings
- **Reranking**: Optional cross-encoder reranking
- **Answer Generation**: RAG with OpenAI LLM support and local fallback
- **FastAPI Server**: REST API for querying and document management

## Project Structure

```
├── api/                    # FastAPI application and frontend static assets
├── configs/                # Runtime and model configuration
├── data/                   # Raw uploads, processed artifacts, and index state
├── generation/             # LLM prompt and answer generation logic
├── ingestion/              # Document loading, chunking, and index building
├── retrieval/              # Vector and lexical retrieval components
├── evaluation/             # Retrieval evaluation workflows
├── experiments/            # Reports and experiment artifacts
├── requirements.txt        # Runtime dependencies
└── Dockerfile              # Container image build instructions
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
python -m api.app
```

Then open:

- `http://localhost:8000/docs`
- `http://localhost:8000/`
- `http://localhost:8000/health`

## Docker Run

Build and start the service with Docker Compose:

```powershell
docker compose up -d --build
```

Stop the service:

```powershell
docker compose down
```

### Docker Notes

- The service exposes port `8000`.
- A named Docker volume `rag_data` persists `/app/data` across container restarts.
- The image uses a single Uvicorn worker because the app keeps index and registry state in-process.

## Index and Data Workflow

If the index artifacts are missing or you add new documents, build or rebuild the index:

```powershell
python -m ingestion.build_index --data-dir data/raw --output-root data/processed/runs
```

The API also supports background rebuilds:

- `POST /index/rebuild`
- `GET /index/status`

If `POST /query` returns `503`, rebuild the index and retry.

## Useful API Endpoints

- `GET /health`
- `GET /documents`
- `POST /documents/upload`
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

