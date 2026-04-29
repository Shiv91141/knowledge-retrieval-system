"""
Train a cross-encoder reranker with LoRA on one fold of CV data.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None


def _read_yaml(path: str | Path) -> dict[str, Any]:
    if yaml is None:
        return {}
    file_path = Path(path)
    if not file_path.exists():
        return {}
    with file_path.open("r", encoding="utf-8") as file:
        payload = yaml.safe_load(file) or {}
    return payload if isinstance(payload, dict) else {}


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            if not isinstance(row, dict):
                raise ValueError(f"{path} line {line_no} must be a JSON object")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def _resolve_target_modules(model_name: str, configured: list[str] | None = None) -> list[str]:
    if configured:
        return configured
    lower_name = model_name.lower()
    if "bert" in lower_name or "minilm" in lower_name:
        return ["query", "key", "value"]
    return ["q_proj", "k_proj", "v_proj"]


def _normalize_model_ref(value: str | Path) -> str:
    raw = str(value).strip()
    path_like = Path(raw)
    if path_like.exists():
        return str(path_like)
    return raw.replace("\\", "/")


class PairwiseRerankerDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.rows[idx]


@dataclass
class TrainResult:
    output_dir: str
    merged_model_dir: str
    adapter_dir: str
    num_train_pairs: int
    num_pairwise_examples: int
    epochs: int
    learning_rate: float
    batch_size: int
    max_length: int
    device: str
    train_loss_history: list[float]
    validation_loss_history: list[float]
    best_epoch: int
    num_validation_pairs: int


def train_reranker(
    train_pairs_path: str | Path,
    output_dir: str | Path,
    config_path: str | Path = "configs/reranker_lora.yaml",
) -> TrainResult:
    config = _read_yaml(config_path)
    model_name = _normalize_model_ref(config.get("model_name", "cross-encoder/ms-marco-MiniLM-L-12-v2"))
    learning_rate = float(config.get("learning_rate", 1e-4))
    batch_size = int(config.get("batch_size", 16))
    num_epochs = int(config.get("num_epochs", 3))
    max_length = int(config.get("max_length", 512))
    lora_r = int(config.get("lora_r", 8))
    lora_alpha = int(config.get("lora_alpha", 16))
    lora_dropout = float(config.get("lora_dropout", 0.05))
    weight_decay = float(config.get("weight_decay", 0.01))
    margin = float(config.get("pairwise_margin", 0.2))
    validation_query_fraction = float(config.get("validation_query_fraction", 0.15))
    min_validation_queries = int(config.get("min_validation_queries", 1))
    early_stopping_patience = int(config.get("early_stopping_patience", 1))
    min_epochs = int(config.get("min_epochs", 1))
    random_seed = int(config.get("random_seed", 13))
    target_modules = _resolve_target_modules(model_name, config.get("target_modules"))

    all_pairs = _load_jsonl(train_pairs_path)
    query_ids = sorted({str(row.get("query_id", "")) for row in all_pairs if row.get("query_id")})
    rng = random.Random(random_seed)
    shuffled_query_ids = list(query_ids)
    rng.shuffle(shuffled_query_ids)

    validation_query_count = 0
    validation_pairs: list[dict[str, Any]] = []
    train_pairs = list(all_pairs)
    if len(shuffled_query_ids) > 1 and validation_query_fraction > 0:
        validation_query_count = max(min_validation_queries, int(round(len(shuffled_query_ids) * validation_query_fraction)))
        validation_query_count = min(validation_query_count, len(shuffled_query_ids) - 1)
        validation_query_ids = set(shuffled_query_ids[:validation_query_count])
        validation_pairs = [row for row in all_pairs if str(row.get("query_id", "")) in validation_query_ids]
        train_pairs = [row for row in all_pairs if str(row.get("query_id", "")) not in validation_query_ids]
        if not validation_pairs or not train_pairs:
            validation_pairs = []
            train_pairs = list(all_pairs)

    train_dataset = PairwiseRerankerDataset(train_pairs)
    validation_dataset = PairwiseRerankerDataset(validation_pairs) if validation_pairs else None
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        queries = [str(item["query"]) for item in batch]
        positive_texts = [str(item["positive_text"]) for item in batch]
        negative_texts = [str(item["negative_text"]) for item in batch]

        positive_encoded = tokenizer(
            queries,
            positive_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        negative_encoded = tokenizer(
            queries,
            negative_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return {
            "positive_input_ids": positive_encoded["input_ids"],
            "positive_attention_mask": positive_encoded["attention_mask"],
            "negative_input_ids": negative_encoded["input_ids"],
            "negative_attention_mask": negative_encoded["attention_mask"],
        }

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate)
    validation_loader = (
        DataLoader(validation_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate)
        if validation_dataset is not None
        else None
    )

    base_model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=1)
    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
    )
    model = get_peft_model(base_model, peft_config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()

    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.MarginRankingLoss(margin=margin)
    loss_history: list[float] = []
    validation_loss_history: list[float] = []
    best_validation_loss = float("inf")
    best_epoch = 0
    best_state_dict = None
    patience_counter = 0

    def _compute_pairwise_loss(batch: dict[str, torch.Tensor]) -> torch.Tensor:
        positive_batch = {
            "input_ids": batch["positive_input_ids"].to(device),
            "attention_mask": batch["positive_attention_mask"].to(device),
        }
        negative_batch = {
            "input_ids": batch["negative_input_ids"].to(device),
            "attention_mask": batch["negative_attention_mask"].to(device),
        }
        positive_scores = model(**positive_batch).logits.view(-1)
        negative_scores = model(**negative_batch).logits.view(-1)
        target = torch.ones_like(positive_scores, device=device)
        return criterion(positive_scores, negative_scores, target)

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        batch_count = 0
        for batch in train_loader:
            optimizer.zero_grad()
            loss = _compute_pairwise_loss(batch)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())
            batch_count += 1

        loss_history.append(running_loss / max(batch_count, 1))

        if validation_loader is not None:
            model.eval()
            validation_running_loss = 0.0
            validation_batch_count = 0
            with torch.no_grad():
                for batch in validation_loader:
                    validation_running_loss += float(_compute_pairwise_loss(batch).item())
                    validation_batch_count += 1
            validation_loss = validation_running_loss / max(validation_batch_count, 1)
            validation_loss_history.append(validation_loss)

            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_epoch = epoch + 1
                best_state_dict = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                if (epoch + 1) >= min_epochs and patience_counter > early_stopping_patience:
                    break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
    elif best_epoch == 0:
        best_epoch = len(loss_history)

    output_root = Path(output_dir)
    adapter_dir = output_root / "adapter"
    merged_model_dir = output_root / "model"
    output_root.mkdir(parents=True, exist_ok=True)

    tokenizer.save_pretrained(adapter_dir)
    model.save_pretrained(adapter_dir)

    merged_model = model
    if isinstance(model, PeftModel):
        merged_model = model.merge_and_unload()
    merged_model.save_pretrained(merged_model_dir)
    tokenizer.save_pretrained(merged_model_dir)

    train_summary = {
        "train_pairs_path": str(train_pairs_path),
        "model_name": model_name,
        "num_train_pairs": len(train_pairs),
        "num_validation_pairs": len(validation_pairs),
        "num_pairwise_examples": len(train_pairs),
        "epochs": len(loss_history),
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "max_length": max_length,
        "pairwise_margin": margin,
        "validation_query_fraction": validation_query_fraction,
        "early_stopping_patience": early_stopping_patience,
        "min_epochs": min_epochs,
        "random_seed": random_seed,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "target_modules": target_modules,
        "device": str(device),
        "train_loss_history": loss_history,
        "validation_loss_history": validation_loss_history,
        "best_epoch": best_epoch,
    }
    with (output_root / "train_summary.json").open("w", encoding="utf-8") as file:
        json.dump(train_summary, file, indent=2)

    return TrainResult(
        output_dir=str(output_root),
        merged_model_dir=str(merged_model_dir),
        adapter_dir=str(adapter_dir),
        num_train_pairs=len(train_pairs),
        num_pairwise_examples=len(train_pairs),
        epochs=len(loss_history),
        learning_rate=learning_rate,
        batch_size=batch_size,
        max_length=max_length,
        device=str(device),
        train_loss_history=loss_history,
        validation_loss_history=validation_loss_history,
        best_epoch=best_epoch,
        num_validation_pairs=len(validation_pairs),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a LoRA reranker on one CV fold.")
    parser.add_argument(
        "--train-pairs",
        required=True,
        help="Path to fold train_pairs.jsonl file",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write model artifacts",
    )
    parser.add_argument(
        "--config",
        default="configs/reranker_lora.yaml",
        help="Path to LoRA training config",
    )
    args = parser.parse_args()
    result = train_reranker(
        train_pairs_path=args.train_pairs,
        output_dir=args.output_dir,
        config_path=args.config,
    )
    print(json.dumps(result.__dict__, indent=2))


if __name__ == "__main__":
    main()
