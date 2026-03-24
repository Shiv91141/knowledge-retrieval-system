# Knowledge Retrieval System

A comprehensive system for document ingestion, dense/hybrid vector retrieval, and answer generation.

## Features

- **Document Ingestion**: Load and process PDFs, markdown, and text files
- **Dense Retrieval**: FAISS-based similarity search with sentence embeddings
- **Reranking**: Fine-tuned cross-encoder for improved ranking
- **Answer Generation**: RAG with LLM integration
- **FastAPI Server**: REST API for querying

## Project Structure

```
├── data/                    # Raw documents, processed chunks, embeddings
├── ingestion/              # Document loading and preprocessing
├── retrieval/              # Dense and hybrid retrieval
├── training/               # Reranker fine-tuning
├── generation/             # LLM answer generation
├── api/                    # FastAPI application
├── experiments/            # Results and analysis
└── configs/                # Configuration files
```

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Configure models and runtime settings in `configs/`

3. Run the API:
   ```bash
   python -m api.app
   ```

## Development

See individual module documentation for detailed usage.

## Commands

Build ingestion, chunk store, and vector index artifacts:

```bash
python -m ingestion.build_index --data-dir data/raw --output-root data/processed/runs
```

Chunking strategy is configurable in `configs/app.yaml`:
- `chunking_strategy: "structure"` (recommended for technical docs)
- `chunking_strategy: "window"` (legacy fixed token windows)
- Structure mode uses bounds (`chunk_min_tokens`, `chunk_max_tokens`) with fixed overlap (`chunk_overlap`).

Run baseline RAG query without API:

```bash
python -m experiments.run_baseline --query "your question" --strategy hybrid
```

Generate retrieval runs:

```bash
python -m evaluation.generate_runs --queries evaluation/queries.json --output-dir evaluation --top-k 10
```

Evaluate generated runs:

```bash
python -m evaluation.evaluate --qrels evaluation/qrels.txt --run-dir evaluation --output experiments/reports/trec_eval_report.json
```
