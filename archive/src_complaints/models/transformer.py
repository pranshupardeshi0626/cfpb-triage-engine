"""Configurable transformer fine-tuning and inference (CPU-friendly, GPU-ready)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# isort: off
# Import torch before numpy/pandas on Windows to prevent DLL initialization conflicts
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

# isort: on
import numpy as np
import pandas as pd
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from complaints.evaluation.metrics import EvalMetrics, compute_classification_metrics
from complaints.utils.logging import get_logger
from complaints.utils.seed import set_seed

logger = get_logger(__name__)


class ComplaintTextDataset(Dataset):
    """Tokenized complaint text dataset (padded dynamically per batch)."""

    def __init__(
        self,
        texts: list[str],
        labels: list[int] | None,
        tokenizer: Any,
        max_length: int,
    ) -> None:
        self.encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
        )
        self.labels = labels

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
        }
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item


@dataclass
class TransformerTrainResult:
    """Artifacts and validation metrics produced by transformer fine-tuning."""

    model_dir: Path
    metrics: EvalMetrics
    train_time_sec: float
    latency_median_ms: float
    latency_p95_ms: float
    train_rows_used: int
    val_rows_used: int
    device: str
    model_name: str
    max_length: int
    epochs_run: int
    used_amp: bool


def _stratified_cap(df: pd.DataFrame, max_rows: int | None, seed: int) -> pd.DataFrame:
    """Cap rows proportionally by product for tractable CPU fine-tuning."""
    if max_rows is None or len(df) <= max_rows:
        return df.reset_index(drop=True)
    counts = df["product"].value_counts()
    frac = max_rows / len(df)
    parts = [
        df[df["product"] == lbl].sample(n=min(cnt, max(10, round(cnt * frac))), random_state=seed)
        for lbl, cnt in counts.items()
    ]
    out = pd.concat(parts, ignore_index=True)
    if len(out) > max_rows:
        out = out.sample(n=max_rows, random_state=seed)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def compute_class_weight_tensor(
    train_y: list[int],
    num_classes: int,
    mode: str,
    device: torch.device,
) -> torch.Tensor | None:
    """Build optional class-weight tensor ('sqrt_balanced', 'balanced', or 'none')."""
    if mode == "none":
        return None
    counts = np.bincount(train_y, minlength=num_classes).astype(float)
    raw_weights = len(train_y) / (num_classes * np.maximum(counts, 1.0))
    if mode == "sqrt_balanced":
        weights = np.sqrt(raw_weights)
    elif mode == "balanced":
        weights = raw_weights
    else:
        raise ValueError(f"Unsupported class_weight_mode: {mode}")
    return torch.tensor(weights, dtype=torch.float, device=device)


def train_transformer_classifier(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cfg: dict[str, Any],
    output_dir: Path,
    model_name_override: str | None = None,
    max_length_override: int | None = None,
    epochs_override: int | None = None,
    class_weight_mode_override: str | None = None,
) -> TransformerTrainResult:
    """Fine-tune a configurable HuggingFace sequence classifier (CPU or CUDA GPU)."""
    seed = int(cfg["project"]["random_seed"])
    set_seed(seed, include_torch=True)

    t_cfg = cfg["transformer"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"

    default_model = (
        t_cfg.get("gpu_model_name", "distilbert-base-uncased")
        if is_cuda
        else t_cfg.get("model_name", "distilbert-base-uncased")
    )
    model_name = str(model_name_override or default_model)
    max_length = int(
        max_length_override
        or (t_cfg.get("gpu_max_length", 256) if is_cuda else t_cfg.get("max_length", 128))
    )
    batch_size = int(t_cfg.get("batch_size", 32))
    epochs = int(
        epochs_override or (t_cfg.get("gpu_epochs", 4) if is_cuda else t_cfg.get("epochs", 3))
    )
    lr = float(
        t_cfg.get("gpu_learning_rate", 3.0e-5) if is_cuda else t_cfg.get("learning_rate", 1.5e-4)
    )
    weight_mode = str(class_weight_mode_override or t_cfg.get("class_weight_mode", "sqrt_balanced"))
    patience = int(t_cfg.get("early_stopping_patience", 2))
    use_amp = bool(is_cuda and t_cfg.get("use_amp", True))

    if not is_cuda and t_cfg.get("cpu_num_threads"):
        torch.set_num_threads(int(t_cfg["cpu_num_threads"]))
    logger.info(
        "Transformer device=%s | model=%s | max_length=%d | epochs=%d | amp=%s | class_weight=%s",
        device.type,
        model_name,
        max_length,
        epochs,
        use_amp,
        weight_mode,
    )

    if not is_cuda:
        cpu_train_cap = t_cfg.get("cpu_max_train_rows")
        cpu_val_cap = t_cfg.get("cpu_max_val_rows")
        train_sub = _stratified_cap(train_df, cpu_train_cap, seed=seed)
        if cpu_val_cap is not None and len(val_df) > int(cpu_val_cap):
            val_sub = val_df.sample(n=int(cpu_val_cap), random_state=seed).reset_index(drop=True)
        else:
            val_sub = val_df.reset_index(drop=True)
    else:
        train_sub = train_df.reset_index(drop=True)
        val_sub = val_df.reset_index(drop=True)

    labels_list = sorted(train_df["product"].unique().tolist())
    label2id = {lbl: idx for idx, lbl in enumerate(labels_list)}
    id2label = {idx: lbl for lbl, idx in label2id.items()}

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=len(labels_list),
            id2label=id2label,
            label2id=label2id,
            local_files_only=True,
        ).to(device)
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=len(labels_list),
            id2label=id2label,
            label2id=label2id,
        ).to(device)

    freeze_n = int(t_cfg.get("cpu_freeze_bottom_layers", 0)) if not is_cuda else 0
    if freeze_n > 0:
        for name, param in model.named_parameters():
            if ".embeddings." in name or any(f".layer.{i}." in name for i in range(freeze_n)):
                param.requires_grad = False
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        logger.info(
            "Froze embeddings + bottom %d layer(s) on CPU (%d / %d trainable params)",
            freeze_n,
            trainable_params,
            total_params,
        )

    train_y = [label2id[p] for p in train_sub["product"].tolist()]
    val_y_str = val_sub["product"].tolist()

    logger.info(
        "Tokenizing train (%d rows) and val (%d rows) with max_length=%d...",
        len(train_sub),
        len(val_sub),
        max_length,
    )
    train_ds = ComplaintTextDataset(train_sub["text"].tolist(), train_y, tokenizer, max_length)
    val_ds = ComplaintTextDataset(val_sub["text"].tolist(), None, tokenizer, max_length)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collator)

    class_weights = compute_class_weight_tensor(train_y, len(labels_list), weight_mode, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )
    total_steps = max(1, len(train_loader) * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    output_dir.mkdir(parents=True, exist_ok=True)
    best_macro_f1 = -1.0
    best_metrics: EvalMetrics | None = None
    no_improve_epochs = 0
    epochs_run = 0

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        epochs_run = epoch
        model.train()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            target = batch["labels"].to(device)

            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, target)

            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            grad_scaler.step(optimizer)
            grad_scaler.update()
            scheduler.step()
            running_loss += float(loss.item())

            if step % 50 == 0 or step == len(train_loader):
                logger.info(
                    "Epoch %d/%d | step %d/%d | avg_loss=%.4f",
                    epoch,
                    epochs,
                    step,
                    len(train_loader),
                    running_loss / step,
                )

        model.eval()
        all_logits: list[np.ndarray] = []
        with torch.no_grad():
            for batch in val_loader:
                with torch.amp.autocast("cuda", enabled=use_amp):
                    outputs = model(
                        input_ids=batch["input_ids"].to(device),
                        attention_mask=batch["attention_mask"].to(device),
                    )
                all_logits.append(outputs.logits.float().cpu().numpy())

        logits_arr = np.concatenate(all_logits, axis=0)
        pred_ids = np.argmax(logits_arr, axis=1)
        pred_labels = [id2label[int(i)] for i in pred_ids]
        epoch_metrics = compute_classification_metrics(val_y_str, pred_labels, labels=labels_list)
        logger.info("Epoch %d Val -> %s", epoch, epoch_metrics.summary_dict())

        if epoch_metrics.macro_f1 > best_macro_f1:
            best_macro_f1 = epoch_metrics.macro_f1
            best_metrics = epoch_metrics
            no_improve_epochs = 0
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            (output_dir / "meta.json").write_text(
                json.dumps(
                    {
                        "model_name": model_name,
                        "max_length": max_length,
                        "labels": labels_list,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        else:
            no_improve_epochs += 1
            logger.info(
                "No val macro-F1 improvement (%d/%d patience).", no_improve_epochs, patience
            )
            if patience > 0 and no_improve_epochs >= patience:
                logger.info("Early stopping triggered at epoch %d.", epoch)
                break

    train_time_sec = round(time.perf_counter() - t_start, 2)
    lat_med, lat_p95 = measure_transformer_latency_ms(
        output_dir, val_sub["text"].tolist(), n_samples=100
    )
    assert best_metrics is not None
    return TransformerTrainResult(
        model_dir=output_dir,
        metrics=best_metrics,
        train_time_sec=train_time_sec,
        latency_median_ms=lat_med,
        latency_p95_ms=lat_p95,
        train_rows_used=len(train_sub),
        val_rows_used=len(val_sub),
        device=device.type,
        model_name=model_name,
        max_length=max_length,
        epochs_run=epochs_run,
        used_amp=use_amp,
    )


def load_transformer_bundle(model_dir: Path) -> tuple[Any, Any, dict[str, Any], torch.device]:
    """Load saved fine-tuned transformer, tokenizer, metadata, and device."""
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model = model.to(device)
    model.eval()
    return model, tokenizer, meta, device


def predict_transformer_batch(
    model_dir: Path,
    texts: list[str],
    batch_size: int = 32,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Run batched inference returning (predicted_labels, probs, raw_logits)."""
    model, tokenizer, meta, device = load_transformer_bundle(model_dir)
    max_length = int(meta["max_length"])
    labels: list[str] = meta["labels"]

    ds = ComplaintTextDataset(texts, None, tokenizer, max_length=max_length)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collator)

    all_logits: list[np.ndarray] = []
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for batch in loader:
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                )
            all_logits.append(outputs.logits.float().cpu().numpy())

    logits = np.concatenate(all_logits, axis=0)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_l = np.exp(shifted)
    probs = exp_l / exp_l.sum(axis=1, keepdims=True)
    pred_labels = [labels[int(i)] for i in np.argmax(probs, axis=1)]
    return pred_labels, probs, logits


def measure_transformer_latency_ms(
    model_dir: Path,
    texts: list[str],
    n_samples: int = 100,
) -> tuple[float, float]:
    """Measure median and p95 single-complaint inference latency (ms)."""
    model, tokenizer, meta, device = load_transformer_bundle(model_dir)
    max_length = int(meta["max_length"])
    subset = texts[: min(n_samples, len(texts))]

    def _infer_one(txt: str) -> None:
        enc = tokenizer(
            txt,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        with torch.no_grad():
            _ = model(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
            )

    _infer_one(subset[0])  # warmup
    latencies: list[float] = []
    for txt in subset:
        t0 = time.perf_counter()
        _infer_one(txt)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(latencies)
    return round(float(np.median(arr)), 2), round(float(np.percentile(arr, 95)), 2)
