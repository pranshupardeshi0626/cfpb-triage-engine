"""Evaluate saved model(s) on the validation split (never touches test)."""

from __future__ import annotations

import argparse
import json

from complaints.config import load_config, resolve_paths
from complaints.data.split import load_splits
from complaints.evaluation.metrics import compute_classification_metrics
from complaints.models.baseline import load_sklearn_model
from complaints.models.transformer import predict_transformer_batch
from complaints.utils.logging import get_logger

logger = get_logger("evaluate_val")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate baseline/transformer on validation split."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument(
        "--model", type=str, default="baseline", choices=["baseline", "transformer"]
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    paths = resolve_paths(cfg)
    splits = load_splits(paths.processed_dir)
    val_df = splits.val
    labels = sorted(splits.train["product"].unique().tolist())

    if args.model == "baseline":
        model_path = paths.models_dir / "baseline_tfidf_logreg.joblib"
        model = load_sklearn_model(model_path)
        preds = model.predict(val_df["text"].tolist())
        metrics = compute_classification_metrics(val_df["product"].tolist(), preds, labels=labels)
        logger.info("Validation (%s) -> %s", args.model, metrics.summary_dict())
        print(json.dumps(metrics.summary_dict(), indent=2))
        return 0

    model_dir = paths.models_dir / "transformer"
    preds, _, _ = predict_transformer_batch(model_dir, val_df["text"].tolist(), batch_size=64)
    metrics = compute_classification_metrics(val_df["product"].tolist(), preds, labels=labels)
    logger.info("Validation (%s) -> %s", args.model, metrics.summary_dict())
    print(json.dumps(metrics.summary_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
