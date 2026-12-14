"""Train the production TF-IDF + LogReg serving model and write model_manifest.json."""

from __future__ import annotations

import argparse
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from sklearn.model_selection import StratifiedKFold

from complaints.config import load_config, resolve_paths
from complaints.data.split import compute_splits_hash, load_splits
from complaints.evaluation.calibration import (
    TemperatureScaler,
    compute_calibration_stats,
    softmax,
)
from complaints.evaluation.metrics import compute_classification_metrics
from complaints.evaluation.review_queue import evaluate_review_thresholds
from complaints.models.baseline import build_tfidf_logreg_pipeline, save_sklearn_model
from complaints.utils.logging import get_logger
from complaints.utils.seed import set_seed
from complaints.utils.tracking import get_git_commit

logger = get_logger("train_serving_model")


def build_model_manifest(
    *,
    git_sha: str,
    data_hash: str,
    metrics: dict[str, Any],
    confidence_threshold: float,
    temperature: float,
    model_file: str = "baseline_tfidf_logreg.joblib",
    scaler_file: str = "temperature_scaler.json",
) -> dict[str, Any]:
    """Build a reproducibility manifest for the production serving artifacts."""
    return {
        "model_name": "tfidf_logreg_balanced",
        "model_version": f"{git_sha}-{data_hash[:8]}",
        "model_file": model_file,
        "scaler_file": scaler_file,
        "git_sha": git_sha,
        "data_hash": data_hash,
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "confidence_threshold": round(float(confidence_threshold), 4),
        "temperature": round(float(temperature), 6),
        "metrics": metrics,
        "created_at_utc": datetime.now(UTC).isoformat(),
    }


def train_and_package(config_path: str | Path = "configs/config.yaml") -> Path:
    """Train TF-IDF + LogReg, fit TemperatureScaler on validation, and write manifest."""
    cfg = load_config(config_path)
    seed = int(cfg["project"]["random_seed"])
    set_seed(seed)
    paths = resolve_paths(cfg)
    paths.models_dir.mkdir(parents=True, exist_ok=True)

    splits = load_splits(paths.processed_dir)
    train_df = splits.train
    val_df = splits.val
    data_hash = compute_splits_hash(paths.processed_dir)
    labels = sorted(train_df["product"].unique().tolist())

    x_train = train_df["text"].tolist()
    y_train = train_df["product"].tolist()
    x_val = val_df["text"].tolist()
    y_val = val_df["product"].tolist()

    logger.info("Training production TF-IDF + LogReg model on %d rows...", len(x_train))
    pipe = build_tfidf_logreg_pipeline(cfg)
    pipe.fit(x_train, y_train)
    model_path = save_sklearn_model(pipe, paths.models_dir / "baseline_tfidf_logreg.joblib")

    classes = list(pipe.classes_)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_val_idx = np.asarray([class_to_idx[c] for c in y_val], dtype=int)

    logits = pipe.decision_function(x_val)
    uncal_probs = softmax(logits)
    y_pred = np.asarray([classes[i] for i in np.argmax(uncal_probs, axis=1)])
    val_metrics = compute_classification_metrics(y_val, y_pred, labels=labels)

    # 5-fold OOF calibration evaluation before fitting final temperature scalar
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cal_probs_oof = np.zeros_like(uncal_probs)
    for tr_idx, va_idx in skf.split(logits, y_val_idx):
        fold_scaler = TemperatureScaler().fit(logits[tr_idx], y_val_idx[tr_idx])
        cal_probs_oof[va_idx] = fold_scaler.predict_proba(logits[va_idx])
    cal_stats = compute_calibration_stats(y_val_idx, cal_probs_oof, n_bins=10)

    final_scaler = TemperatureScaler().fit(logits, y_val_idx)
    scaler_path = final_scaler.save(paths.models_dir / "temperature_scaler.json")

    threshold = float(cfg["review_queue"]["confidence_threshold"])
    sweep_df = evaluate_review_thresholds(
        np.asarray(y_val), y_pred, cal_probs_oof.max(axis=1), thresholds=(threshold,)
    )
    rq_row = sweep_df.iloc[0].to_dict()

    manifest = build_model_manifest(
        git_sha=get_git_commit(paths.root),
        data_hash=data_hash,
        metrics={
            "val_accuracy": val_metrics.accuracy,
            "val_macro_f1": val_metrics.macro_f1,
            "val_weighted_f1": val_metrics.weighted_f1,
            "val_calibrated_ece": cal_stats.ece,
            "val_calibrated_nll": cal_stats.nll,
            "val_auto_coverage": float(rq_row["auto_coverage"]),
            "val_auto_accuracy": float(rq_row["auto_accuracy"]),
        },
        confidence_threshold=threshold,
        temperature=final_scaler.temperature,
        model_file=model_path.name,
        scaler_file=scaler_path.name,
    )
    manifest_path = paths.models_dir / "model_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Saved serving manifest to %s", manifest_path)
    return manifest_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train serving baseline and write models/model_manifest.json."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    train_and_package(args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
