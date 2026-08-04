# Evaluation Pipeline

Production-style retrieval evaluation is organized around TREC-style files.

## Files

- `queries.json`: query set keyed by qid
- `qrels.txt`: ground-truth relevance judgments
- `run_dense.txt`, `run_sparse.txt`, `run_hybrid.txt`, `run_rerank.txt`: generated retrieval outputs
- `label_dataset.json`: pooled candidate chunks for human labeling

## Qrels generation workflow

1. Build a labeling dataset by pooling candidates from multiple retrievers:

```powershell
python -m evaluation.build_label_dataset --queries evaluation/queries.json --output evaluation/label_dataset.json --pool-top-k 20
```

2. Manually annotate `evaluation/label_dataset.json`:

- `2` for highly relevant
- `1` for partially relevant
- `0` for irrelevant

3. Convert labels into `qrels.txt`:

```powershell
python -m evaluation.labels_to_qrels --labels evaluation/label_dataset.json --output evaluation/qrels.txt
```

## Generate retrieval runs

```powershell
python -m evaluation.generate_runs --queries evaluation/queries.json --output-dir evaluation --top-k 10
```

## Evaluate generated runs

```powershell
python -m evaluation.evaluate --qrels evaluation/qrels.txt --run-dir evaluation --output experiments/reports/trec_eval_report.json
```

## Notes

- If `pytrec_eval` is installed, `evaluation.evaluate` uses it automatically.
- If `pytrec_eval` is not available, the evaluation module falls back to a built-in evaluator for supported metrics.
- Generated run files and evaluation artifacts are not intended to be checked into git by default.
