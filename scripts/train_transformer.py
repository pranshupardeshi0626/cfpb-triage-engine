"""Phase 3 CLI: Fine-tune configurable transformer and compare models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# isort: off
# Import torch via transformer module before pandas/numpy on Windows
from complaints.models.transformer import (
    predict_transformer_batch,
    train_transformer_classifier,
)
# isort: on

import numpy as np
import pandas as pd

from complaints.config import load_config, resolve_paths
from complaints.data.split import compute_splits_hash, load_splits
from complaints.evaluation.metrics import compute_classification_metrics, save_metrics_artifacts
from complaints.utils.logging import get_logger
from complaints.utils.seed import set_seed
from complaints.utils.tracking import start_mlflow_run

logger = get_logger("train_transformer")

MAIN_CLASSES: tuple[str, ...] = (
    "Debt collection",
    "Checking or savings account",
    "Credit card",
    "Money transfer, virtual currency, or money service",
    "Mortgage",
    "Vehicle loan or lease",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune transformer and build Phase 3 comparison."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    return parser.parse_args()


def _per_class_f1_map(per_class_df: pd.DataFrame) -> dict[str, float]:
    return dict(zip(per_class_df["product"], per_class_df["f1"], strict=True))


def _estimate_compute_cost_per_1k(latency_median_ms: float, hourly_cpu_usd: float = 0.05) -> float:
    """Estimate CPU compute cost ($) per 1,000 single predictions on a small 2-vCPU instance."""
    hours_per_1k = (latency_median_ms / 1000.0) * 1000.0 / 3600.0
    return round(hours_per_1k * hourly_cpu_usd, 5)


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(cfg["project"]["random_seed"])
    set_seed(seed, include_torch=True)
    paths = resolve_paths(cfg)
    paths.models_dir.mkdir(parents=True, exist_ok=True)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)

    splits = load_splits(paths.processed_dir)
    train_df = splits.train
    val_df = splits.val
    data_hash = compute_splits_hash(paths.processed_dir)
    labels = sorted(train_df["product"].unique().tolist())

    model_out_dir = paths.models_dir / "transformer"
    res = train_transformer_classifier(train_df, val_df, cfg, output_dir=model_out_dir)

    # Ensure we also score the FULL validation split (15,114 rows) for apples-to-apples comparison
    full_preds, full_probs, full_logits = predict_transformer_batch(
        model_out_dir, val_df["text"].tolist(), batch_size=64
    )
    full_metrics = compute_classification_metrics(
        val_df["product"].tolist(), full_preds, labels=labels
    )
    # Persist full validation logits/probs for Phase 4 calibration & error analysis
    np.savez_compressed(
        paths.interim_dir / "transformer_val_outputs.npz",
        logits=full_logits,
        probs=full_probs,
        y_true=np.asarray(val_df["product"].tolist()),
        y_pred=np.asarray(full_preds),
        labels=np.asarray(labels),
    )

    artifacts = save_metrics_artifacts(
        full_metrics,
        paths.reports_dir,
        prefix="transformer_val",
        title=f"Transformer ({cfg['transformer']['model_name']}) Val: June 2026",
    )

    with start_mlflow_run(
        experiment_name="cfpb-complaint-classifier",
        run_name="transformer_time_split",
        repo_root=paths.root,
        tags={"phase": "3", "split_type": "time", "data_hash": data_hash},
    ) as (mlflow, run):
        t_cfg = cfg["transformer"]
        mlflow.log_params(
            {
                "model_name": t_cfg["model_name"],
                "max_length": t_cfg["max_length"],
                "batch_size": t_cfg["batch_size"],
                "epochs": t_cfg["epochs"],
                "learning_rate": t_cfg["learning_rate"],
                "train_rows_used": res.train_rows_used,
                "val_rows_evaluated": len(val_df),
                "device": res.device,
                "seed": seed,
            }
        )
        mlflow.log_metrics(
            {
                **full_metrics.summary_dict(),
                "train_time_sec": res.train_time_sec,
                "latency_median_ms": res.latency_median_ms,
                "latency_p95_ms": res.latency_p95_ms,
            }
        )
        for p in artifacts.values():
            mlflow.log_artifact(str(p))
        mlflow_run_id = run.info.run_id

    # Assemble Phase 3 comparison table across Baseline + Transformer
    phase2_path = Path(paths.reports_dir) / "phase2_summary.json"
    phase2_data = json.loads(phase2_path.read_text(encoding="utf-8"))
    baseline_per_class = pd.read_csv(paths.reports_dir / "baseline_val_per_class.csv")
    baseline_f1_map = _per_class_f1_map(baseline_per_class)
    transformer_f1_map = _per_class_f1_map(full_metrics.per_class)

    comparison_rows: list[dict] = []
    for item in phase2_data["results"]:
        if item["split_type"] != "time":
            continue
        is_dummy = "Majority" in item["model"]
        row = {
            "model": item["model"],
            "accuracy": round(item["accuracy"], 4),
            "macro_f1": round(item["macro_f1"], 4),
            "weighted_f1": round(item["weighted_f1"], 4),
            "train_time_sec": item["train_time_sec"],
            "latency_median_ms": item["latency_median_ms"],
            "latency_p95_ms": item["latency_p95_ms"],
            "est_cost_per_1k_usd": 0.0
            if is_dummy
            else _estimate_compute_cost_per_1k(item["latency_median_ms"]),
        }
        for cls in MAIN_CLASSES:
            row[f"f1_{cls[:18]}"] = 0.0 if is_dummy else baseline_f1_map.get(cls, 0.0)
        comparison_rows.append(row)

    trans_row = {
        "model": f"Transformer ({cfg['transformer']['model_name']})",
        "accuracy": round(full_metrics.accuracy, 4),
        "macro_f1": round(full_metrics.macro_f1, 4),
        "weighted_f1": round(full_metrics.weighted_f1, 4),
        "train_time_sec": res.train_time_sec,
        "latency_median_ms": res.latency_median_ms,
        "latency_p95_ms": res.latency_p95_ms,
        "est_cost_per_1k_usd": _estimate_compute_cost_per_1k(res.latency_median_ms),
    }
    for cls in MAIN_CLASSES:
        trans_row[f"f1_{cls[:18]}"] = transformer_f1_map.get(cls, 0.0)
    comparison_rows.append(trans_row)

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(paths.reports_dir / "phase3_model_comparison.csv", index=False)

    summary_payload = {
        "data_hash": data_hash,
        "mlflow_run_id": mlflow_run_id,
        "transformer": {
            "model_name": cfg["transformer"]["model_name"],
            "device": res.device,
            "train_rows_used": res.train_rows_used,
            "val_rows_evaluated": len(val_df),
            "train_time_sec": res.train_time_sec,
            "latency_median_ms": res.latency_median_ms,
            "latency_p95_ms": res.latency_p95_ms,
            **full_metrics.summary_dict(),
        },
        "comparison": comparison_rows,
    }
    (paths.reports_dir / "phase3_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    logger.info("Phase 3 Transformer Val -> %s", full_metrics.summary_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
