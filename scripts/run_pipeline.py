"""End-to-end training, calibration, validation evaluation, and artifact export."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.calibrate import (
    compute_calibration_stats,
    cross_fit_temperature,
    save_temperature,
    softmax,
)
from src.data import clean_complaints, load_config, load_raw_csvs, split_by_date, validate_splits
from src.evaluate import (
    compute_metrics,
    evaluate_thresholds,
    plot_coverage_and_reliability,
    save_confusion_matrix,
)
from src.model import build_logreg_pipeline, build_majority_model, save_artifact, save_manifest
from src.predict import load_serving_bundle, predict


def prepare_datasets(config: dict) -> tuple:
    """Load raw CSVs, clean narratives, split chronologically, and save parquet files."""
    processed_dir = Path(config["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    raw_df = load_raw_csvs(config["paths"]["raw_dir"])
    cleaned_df = clean_complaints(raw_df, config)
    train_df, val_df, test_df = split_by_date(cleaned_df, config)
    validate_splits(train_df, val_df, test_df, config)
    train_df.to_parquet(processed_dir / "train.parquet", index=False)
    val_df.to_parquet(processed_dir / "val.parquet", index=False)
    test_df.to_parquet(processed_dir / "test.parquet", index=False)
    return train_df, val_df, test_df


def summarize_top_confusions(cm: np.ndarray, labels: list[str], top_n: int = 5) -> list[dict]:
    """Extract the largest off-diagonal confusion counts for error analysis."""
    pairs = []
    for i, true_label in enumerate(labels):
        for j, pred_label in enumerate(labels):
            if i != j and cm[i, j] > 0:
                pairs.append({"true": true_label, "predicted": pred_label, "count": int(cm[i, j])})
    return sorted(pairs, key=lambda item: item["count"], reverse=True)[:top_n]


def check_parity(val_df, config_path: str) -> None:
    """Verify full 500-row parity against reports/parity_before.csv if present."""
    parity_path = Path("reports/parity_before.csv")
    if not parity_path.exists():
        return
    import pandas as pd

    before_df = pd.read_csv(parity_path)
    bundle = load_serving_bundle(config_path)
    for row_before, (_, row_val) in zip(
        before_df.itertuples(index=False), val_df.head(len(before_df)).iterrows(), strict=True
    ):
        out = predict(row_val["text"], bundle=bundle)
        assert out["predicted_product"] == row_before.predicted_product
        assert abs(out["confidence"] - float(row_before.confidence)) < 1e-3
        assert out["needs_review"] == bool(row_before.needs_review)
    print(f"Parity check PASSED on {len(before_df)} validation rows.")


def main() -> None:
    """Run data prep, baseline training, calibration, validation plots, and manifest export."""
    config = load_config("configs/config.yaml")
    train_df, val_df, test_df = prepare_datasets(config)
    models_dir = Path(config["paths"]["models_dir"])
    reports_dir = Path(config["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    majority = build_majority_model().fit(train_df["text"], train_df["product"])
    model = build_logreg_pipeline(config).fit(train_df["text"], train_df["product"])
    save_artifact(model, models_dir / "baseline_tfidf_logreg.joblib")

    classes = list(model.classes_)
    maj_metrics = compute_metrics(val_df["product"], majority.predict(val_df["text"]), classes)
    val_pred = model.predict(val_df["text"])
    val_metrics = compute_metrics(val_df["product"], val_pred, classes)

    y_val_idx = np.array([classes.index(label) for label in val_df["product"]])
    val_logits = model.decision_function(val_df["text"])
    uncal_stats = compute_calibration_stats(y_val_idx, softmax(val_logits))
    cal_probs, temperature = cross_fit_temperature(val_logits, y_val_idx, config["random_seed"])
    cal_stats = compute_calibration_stats(y_val_idx, cal_probs)
    save_temperature(temperature, models_dir / "temperature_scaler.json")

    sweep_df = evaluate_thresholds(val_df["product"].to_numpy(), val_pred, cal_probs.max(axis=1))
    sweep_df.to_csv(reports_dir / "threshold_sweep.csv", index=False)
    save_confusion_matrix(
        np.array(val_metrics["confusion_matrix"]),
        classes,
        reports_dir,
        "val",
        "Validation Confusion Matrix (Row-Normalized)",
    )
    plot_coverage_and_reliability(sweep_df, uncal_stats, cal_stats, temperature, reports_dir)

    row_at_thr = sweep_df.loc[sweep_df["threshold"] == config["review_threshold"]].iloc[0]
    val_metrics["per_class"].to_csv(reports_dir / "val_per_class.csv", index=False)
    summary = {
        "splits": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "majority_val": {"accuracy": maj_metrics["accuracy"], "macro_f1": maj_metrics["macro_f1"]},
        "logreg_val": {
            "accuracy": val_metrics["accuracy"],
            "macro_f1": val_metrics["macro_f1"],
            "uncalibrated_ece": uncal_stats["ece"],
            "calibrated_ece": cal_stats["ece"],
            "temperature": temperature,
            "auto_coverage": float(row_at_thr["auto_coverage"]),
            "auto_accuracy": float(row_at_thr["auto_accuracy"]),
        },
        "top_confusions": summarize_top_confusions(
            np.array(val_metrics["confusion_matrix"]), classes
        ),
        "per_class": val_metrics["per_class"].to_dict(orient="records"),
    }
    (reports_dir / "val_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_manifest(
        models_dir / "model_manifest.json",
        summary["splits"],
        summary["logreg_val"],
        config["review_threshold"],
        temperature,
    )
    print(json.dumps(summary["logreg_val"], indent=2))
    check_parity(val_df, "configs/config.yaml")


if __name__ == "__main__":
    main()
