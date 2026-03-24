# Evaluation Pipeline

Production-style retrieval evaluation is organized around TREC-style files:

- `queries.json`: qid-keyed query set
- `qrels.txt`: ground-truth relevance judgments
- `run_dense.txt`, `run_sparse.txt`, `run_hybrid.txt`, `run_rerank.txt`: retrieval outputs
- `label_dataset.json`: pooled candidate chunks for human labeling

Qrels generation workflow:

1. Build a labeling dataset by pooling candidates from multiple retrievers:

```bash
python -m evaluation.build_label_dataset --queries evaluation/queries.json --output evaluation/label_dataset.json --pool-top-k 20
```

2. Manually fill `relevance` in `evaluation/label_dataset.json` using:

- `2` for highly relevant
- `1` for partially relevant
- `0` for judged irrelevant

3. Convert labeled data into `qrels.txt`:

```bash
python -m evaluation.labels_to_qrels --labels evaluation/label_dataset.json --output evaluation/qrels.txt
```

Generate run files:

```bash
python -m evaluation.generate_runs --queries evaluation/queries.json --output-dir evaluation --top-k 10
```

Evaluate generated runs:

```bash
python -m evaluation.evaluate --qrels evaluation/qrels.txt --run-dir evaluation --output experiments/reports/trec_eval_report.json
```

If `pytrec_eval` is installed, `evaluation.evaluate` uses it automatically. Otherwise it falls back to a built-in evaluator for the supported metrics.
