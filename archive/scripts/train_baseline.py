"""Phase 2 CLI: Train majority & TF-IDF+LogReg baselines, log to MLflow, compare random split."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from complaints.config import load_config, resolve_paths
from complaints.data.split import compute_splits_hash, load_splits
from complaints.evaluation.metrics import compute_classification_metrics, save_metrics_artifacts
from complaints.models.baseline import (
    build_majority_baseline,
    build_tfidf_logreg_pipeline,
    save_sklearn_model,
)
from complaints.utils.logging import get_logger
from complaints.utils.seed import set_seed
from complaints.utils.tracking import start_mlflow_run

logger = get_logger("train_baseline")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Phase 2 baseline models on train split.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    return parser.parse_args()


def _measure_single_latency_ms(
    model, texts: list[str], n_samples: int = 200
) -> tuple[float, float]:
    """Measure median and p95 per-complaint inference latency in milliseconds."""
    subset = texts[: min(n_samples, len(texts))]
    latencies_ms: list[float] = []
    # Warm up once
    model.predict([subset[0]])
    for txt in subset:
        t0 = time.perf_counter()
        model.predict_proba([txt])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(latencies_ms)
    return round(float(np.median(arr)), 3), round(float(np.percentile(arr, 95)), 3)


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(cfg["project"]["random_seed"])
    set_seed(seed)
    paths = resolve_paths(cfg)
    paths.models_dir.mkdir(parents=True, exist_ok=True)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)

    # Load only train and val (NEVER touch test during baseline training/tuning)
    splits = load_splits(paths.processed_dir)
    train_df = splits.train
    val_df = splits.val
    data_hash = compute_splits_hash(paths.processed_dir)
    labels = sorted(train_df["product"].unique().tolist())

    x_train = train_df["text"].tolist()
    y_train = train_df["product"].tolist()
    x_val = val_df["text"].tolist()
    y_val = val_df["product"].tolist()

    results_rows: list[dict] = []

    # 1. Majority-class baseline
    logger.info("Training Majority Class baseline on %d rows...", len(x_train))
    t0 = time.perf_counter()
    dummy = build_majority_baseline()
    dummy.fit(x_train, y_train)
    dummy_train_sec = round(time.perf_counter() - t0, 3)

    dummy_preds = dummy.predict(x_val)
    dummy_metrics = compute_classification_metrics(y_val, dummy_preds, labels=labels)
    save_sklearn_model(dummy, paths.models_dir / "baseline_majority.joblib")

    with start_mlflow_run(
        experiment_name="cfpb-complaint-classifier",
        run_name="baseline_majority_time_split",
        repo_root=paths.root,
        tags={"phase": "2", "split_type": "time", "data_hash": data_hash},
    ) as (mlflow, _):
        mlflow.log_params(
            {
                "model": "DummyClassifier(most_frequent)",
                "train_rows": len(x_train),
                "val_rows": len(x_val),
            }
        )
        mlflow.log_metrics({**dummy_metrics.summary_dict(), "train_time_sec": dummy_train_sec})

    results_rows.append(
        {
            "model": "Majority Class (Time Split)",
            "split_type": "time",
            **dummy_metrics.summary_dict(),
            "train_time_sec": dummy_train_sec,
            "latency_median_ms": 0.0,
            "latency_p95_ms": 0.0,
        }
    )
    logger.info("Majority Class Val -> %s", dummy_metrics.summary_dict())

    # 2. TF-IDF (1-2 grams) + Logistic Regression (class_weight="balanced")
    logger.info("Training TF-IDF + LogisticRegression baseline on %d rows...", len(x_train))
    t0 = time.perf_counter()
    tfidf_pipe = build_tfidf_logreg_pipeline(cfg)
    tfidf_pipe.fit(x_train, y_train)
    tfidf_train_sec = round(time.perf_counter() - t0, 3)

    val_preds = tfidf_pipe.predict(x_val)
    val_metrics = compute_classification_metrics(y_val, val_preds, labels=labels)
    lat_med, lat_p95 = _measure_single_latency_ms(tfidf_pipe, x_val)

    model_path = save_sklearn_model(tfidf_pipe, paths.models_dir / "baseline_tfidf_logreg.joblib")
    artifacts = save_metrics_artifacts(
        val_metrics,
        paths.reports_dir,
        prefix="baseline_val",
        title="TF-IDF + LogReg (Validation: June 2026)",
    )

    with start_mlflow_run(
        experiment_name="cfpb-complaint-classifier",
        run_name="baseline_tfidf_logreg_time_split",
        repo_root=paths.root,
        tags={"phase": "2", "split_type": "time", "data_hash": data_hash},
    ) as (mlflow, run):
        b_cfg = cfg["baseline"]
        mlflow.log_params(
            {
                "model": "TF-IDF + LogisticRegression",
                "ngram_range": str(b_cfg["tfidf_ngram_range"]),
                "max_features": b_cfg["tfidf_max_features"],
                "min_df": b_cfg["tfidf_min_df"],
                "sublinear_tf": b_cfg["tfidf_sublinear_tf"],
                "logreg_c": b_cfg["logreg_c"],
                "class_weight": b_cfg["class_weight"],
                "train_rows": len(x_train),
                "val_rows": len(x_val),
                "seed": seed,
            }
        )
        mlflow.log_metrics(
            {
                **val_metrics.summary_dict(),
                "train_time_sec": tfidf_train_sec,
                "latency_median_ms": lat_med,
                "latency_p95_ms": lat_p95,
            }
        )
        for p in artifacts.values():
            mlflow.log_artifact(str(p))
        mlflow.log_artifact(str(model_path))
        mlflow_run_id = run.info.run_id

    results_rows.append(
        {
            "model": "TF-IDF + LogReg (Time Split)",
            "split_type": "time",
            **val_metrics.summary_dict(),
            "train_time_sec": tfidf_train_sec,
            "latency_median_ms": lat_med,
            "latency_p95_ms": lat_p95,
        }
    )
    logger.info(
        "TF-IDF + LogReg Time-Split Val -> %s | train=%.2fs | latency p50=%.2fms p95=%.2fms",
        val_metrics.summary_dict(),
        tfidf_train_sec,
        lat_med,
        lat_p95,
    )

    # 3. Random-Split Comparison (same train+val pool, identical split sizes)
    logger.info(
        "Running Random-Split comparison on Mar-Jun pool (%d + %d rows)...",
        len(train_df),
        len(val_df),
    )
    pool_df = pd.concat([train_df, val_df], ignore_index=True)
    rand_train_df, rand_val_df = train_test_split(
        pool_df,
        test_size=len(val_df),
        random_state=seed,
        shuffle=True,
    )
    t0 = time.perf_counter()
    rand_pipe = build_tfidf_logreg_pipeline(cfg)
    rand_pipe.fit(rand_train_df["text"].tolist(), rand_train_df["product"].tolist())
    rand_train_sec = round(time.perf_counter() - t0, 3)

    rand_preds = rand_pipe.predict(rand_val_df["text"].tolist())
    rand_metrics = compute_classification_metrics(
        rand_val_df["product"].tolist(), rand_preds, labels=labels
    )

    with start_mlflow_run(
        experiment_name="cfpb-complaint-classifier",
        run_name="baseline_tfidf_logreg_random_split",
        repo_root=paths.root,
        tags={"phase": "2", "split_type": "random", "data_hash": data_hash},
    ) as (mlflow, _):
        mlflow.log_params(
            {
                "model": "TF-IDF + LogisticRegression (Random Split)",
                "train_rows": len(rand_train_df),
                "val_rows": len(rand_val_df),
                "seed": seed,
            }
        )
        mlflow.log_metrics({**rand_metrics.summary_dict(), "train_time_sec": rand_train_sec})

    results_rows.append(
        {
            "model": "TF-IDF + LogReg (Random Split)",
            "split_type": "random",
            **rand_metrics.summary_dict(),
            "train_time_sec": rand_train_sec,
            "latency_median_ms": lat_med,
            "latency_p95_ms": lat_p95,
        }
    )
    logger.info("TF-IDF + LogReg Random-Split Val -> %s", rand_metrics.summary_dict())

    comparison_df = pd.DataFrame(results_rows)
    comparison_df.to_csv(paths.reports_dir / "phase2_baseline_comparison.csv", index=False)

    summary_payload = {
        "data_hash": data_hash,
        "mlflow_run_id": mlflow_run_id,
        "results": results_rows,
        "time_vs_random_gap": {
            "accuracy_diff": round(rand_metrics.accuracy - val_metrics.accuracy, 4),
            "macro_f1_diff": round(rand_metrics.macro_f1 - val_metrics.macro_f1, 4),
            "weighted_f1_diff": round(rand_metrics.weighted_f1 - val_metrics.weighted_f1, 4),
        },
    }
    (paths.reports_dir / "phase2_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
