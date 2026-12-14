"""Phase 4 CLI: Calibration, review-queue threshold tuning, fraud P/R view, and 50 mistakes."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from complaints.config import load_config, resolve_paths
from complaints.data.split import compute_splits_hash, load_splits
from complaints.evaluation.calibration import (
    TemperatureScaler,
    compute_calibration_stats,
    plot_reliability_diagram,
    softmax,
)
from complaints.evaluation.error_analysis import export_validation_mistakes
from complaints.evaluation.review_queue import (
    evaluate_review_thresholds,
    plot_coverage_vs_accuracy,
    recall_at_fixed_precision,
    select_threshold_for_target_accuracy,
)
from complaints.models.baseline import load_sklearn_model
from complaints.utils.logging import get_logger
from complaints.utils.seed import set_seed
from complaints.utils.tracking import start_mlflow_run

logger = get_logger("phase4_analysis")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 4 calibration & error analysis on val.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--target-auto-acc", type=float, default=0.90)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(cfg["project"]["random_seed"])
    set_seed(seed)
    paths = resolve_paths(cfg)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    paths.models_dir.mkdir(parents=True, exist_ok=True)

    splits = load_splits(paths.processed_dir)
    val_df = splits.val.reset_index(drop=True)
    data_hash = compute_splits_hash(paths.processed_dir)

    model = load_sklearn_model(paths.models_dir / "baseline_tfidf_logreg.joblib")
    classes: list[str] = list(model.classes_)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    x_val = val_df["text"].tolist()
    y_val_str = val_df["product"].to_numpy()
    y_val_idx = np.asarray([class_to_idx[c] for c in y_val_str], dtype=int)

    logger.info("Computing validation logits & uncalibrated probabilities (%d rows)...", len(x_val))
    logits = model.decision_function(x_val)
    uncal_probs = softmax(logits)
    y_pred_idx = np.argmax(uncal_probs, axis=1)
    y_pred_str = np.asarray([classes[i] for i in y_pred_idx])

    uncal_stats = compute_calibration_stats(y_val_idx, uncal_probs, n_bins=10)

    # 5-fold OOF Temperature Scaling on validation so threshold & ECE are strictly unbiased
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cal_probs_oof = np.zeros_like(uncal_probs)
    fold_temps: list[float] = []
    for tr_idx, va_idx in skf.split(logits, y_val_idx):
        scaler_fold = TemperatureScaler().fit(logits[tr_idx], y_val_idx[tr_idx])
        cal_probs_oof[va_idx] = scaler_fold.predict_proba(logits[va_idx])
        fold_temps.append(scaler_fold.temperature)

    cal_stats = compute_calibration_stats(y_val_idx, cal_probs_oof, n_bins=10)

    # Fit final 1-parameter scaler on full validation for serving & Phase 5 test evaluation
    final_scaler = TemperatureScaler().fit(logits, y_val_idx)
    scaler_path = final_scaler.save(paths.models_dir / "temperature_scaler.json")
    logger.info(
        "Calibration (5-fold OOF) | Uncal ECE=%.4f NLL=%.4f -> Calibrated (T=%.3f) ECE=%.4f NLL=%.4f",
        uncal_stats.ece,
        uncal_stats.nll,
        final_scaler.temperature,
        cal_stats.ece,
        cal_stats.nll,
    )

    rel_plot_path = plot_reliability_diagram(
        uncal_stats,
        cal_stats,
        final_scaler.temperature,
        paths.reports_dir / "phase4_reliability_curve.png",
    )

    # 2. Human-review queue threshold sweep on calibrated OOF confidences
    cal_conf = cal_probs_oof.max(axis=1)
    sweep_df = evaluate_review_thresholds(y_val_str, y_pred_str, cal_conf)
    sweep_csv = paths.reports_dir / "phase4_coverage_vs_accuracy.csv"
    sweep_df.to_csv(sweep_csv, index=False)

    chosen = select_threshold_for_target_accuracy(sweep_df, target_accuracy=args.target_auto_acc)
    chosen_thr = float(chosen["threshold"])
    cov_plot_path = plot_coverage_vs_accuracy(
        sweep_df, chosen_thr, paths.reports_dir / "phase4_coverage_vs_accuracy.png"
    )
    logger.info("Chosen review threshold=%.2f -> %s", chosen_thr, chosen)

    # 3. Cost-sensitive precision/recall view for fraud/scam-prone categories
    fraud_categories = [
        "Money transfer, virtual currency, or money service",
        "Checking or savings account",
        "Credit card",
    ]
    cost_sensitive_rows: list[dict] = []
    for cat in fraud_categories:
        cat_idx = class_to_idx[cat]
        y_bin = (y_val_idx == cat_idx).astype(int)
        scores = cal_probs_oof[:, cat_idx]
        for row in recall_at_fixed_precision(y_bin, scores, target_precisions=(0.80, 0.85, 0.90)):
            cost_sensitive_rows.append({"product": cat, **row})

    cost_df = pd.DataFrame(cost_sensitive_rows)
    cost_csv = paths.reports_dir / "phase4_fraud_recall_at_precision.csv"
    cost_df.to_csv(cost_csv, index=False)

    # Also measure accuracy specifically on complaints whose Issue mentions fraud/scam/unauthorized
    fraud_issue_mask = val_df["issue"].str.contains(
        "fraud|scam|unauthor|identity", case=False, na=False
    )
    fraud_issue_total = int(fraud_issue_mask.sum())
    fraud_issue_acc = float((y_val_str[fraud_issue_mask] == y_pred_str[fraud_issue_mask]).mean())
    fraud_issue_review = float((cal_conf[fraud_issue_mask] < chosen_thr).mean())

    # 4. Export 50 validation mistakes for error analysis
    mistakes_csv = paths.reports_dir / "phase4_50_mistakes.csv"
    export_validation_mistakes(val_df, y_pred_str, cal_conf, mistakes_csv, n_samples=50, seed=seed)

    summary = {
        "data_hash": data_hash,
        "temperature": round(final_scaler.temperature, 4),
        "fold_temperatures": [round(t, 4) for t in fold_temps],
        "uncalibrated": {
            "ece": uncal_stats.ece,
            "nll": uncal_stats.nll,
            "brier": uncal_stats.brier,
        },
        "calibrated_oof": {
            "ece": cal_stats.ece,
            "nll": cal_stats.nll,
            "brier": cal_stats.brier,
        },
        "review_queue": chosen,
        "fraud_issue_subset": {
            "count": fraud_issue_total,
            "accuracy": round(fraud_issue_acc, 4),
            "sent_to_human_review_share": round(fraud_issue_review, 4),
        },
    }
    summary_json = paths.reports_dir / "phase4_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with start_mlflow_run(
        experiment_name="cfpb-complaint-classifier",
        run_name="phase4_calibration_review_queue",
        repo_root=paths.root,
        tags={"phase": "4", "data_hash": data_hash},
    ) as (mlflow, _):
        mlflow.log_params(
            {
                "calibrator": "TemperatureScaler (5-fold OOF)",
                "temperature": round(final_scaler.temperature, 4),
                "chosen_confidence_threshold": chosen_thr,
            }
        )
        mlflow.log_metrics(
            {
                "uncal_ece": uncal_stats.ece,
                "cal_ece": cal_stats.ece,
                "uncal_nll": uncal_stats.nll,
                "cal_nll": cal_stats.nll,
                "auto_coverage": float(chosen["auto_coverage"]),
                "human_review_share": float(chosen["human_review_share"]),
                "auto_accuracy": float(chosen["auto_accuracy"]),
            }
        )
        for art in (rel_plot_path, cov_plot_path, sweep_csv, cost_csv, mistakes_csv, scaler_path):
            mlflow.log_artifact(str(art))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
