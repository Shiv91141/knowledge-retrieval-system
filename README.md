# Knowledge Retrieval System

A comprehensive system for document ingestion, dense vector retrieval, and answer generation using fine-tuned reranking.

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
├── retrieval/              # Vector search and reranking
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

## Phase 1 Commands

Build ingestion, chunk store, and vector index artifacts:

```bash
python -m ingestion.build_index --data-dir data/raw --output-root data/processed/runs
```

Run baseline RAG query without API:

```bash
python -m experiments.run_baseline --query "your question"
```

Run evaluation and save report:

```bash
python -m training.run_evaluation --retrieval-file path/to/retrieval_eval.json --qa-file path/to/qa_eval.json
```
