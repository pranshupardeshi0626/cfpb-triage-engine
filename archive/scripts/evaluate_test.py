"""Phase 5 CLI: Final one-time test evaluation with explicit guard flag and audit log."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from complaints.config import load_config, resolve_paths
from complaints.data.split import compute_splits_hash, load_splits
from complaints.evaluation.calibration import (
    TemperatureScaler,
    compute_calibration_stats,
    plot_reliability_diagram,
    softmax,
)
from complaints.evaluation.metrics import compute_classification_metrics, save_metrics_artifacts
from complaints.models.baseline import load_sklearn_model
from complaints.utils.logging import get_logger
from complaints.utils.tracking import get_git_commit, start_mlflow_run

logger = get_logger("evaluate_test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate final selected model on the locked test split (run ONCE)."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument(
        "--confirm-final-test",
        action="store_true",
        help="Required safety flag confirming final one-time test evaluation.",
    )
    parser.add_argument(
        "--reason",
        type=str,
        default="",
        help="Written reason required for any repeated test evaluation (logged to audit log).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.confirm_final_test:
        logger.error(
            "REFUSING TO RUN TEST EVALUATION: pass --confirm-final-test explicitly "
            "to protect test-set discipline (Rule 2)."
        )
        return 2

    cfg = load_config(args.config)
    paths = resolve_paths(cfg)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)

    # Audit every test evaluation invocation immediately; require --reason on repeated runs
    audit_path = paths.reports_dir / "test_eval_audit.log"
    prior_completed = audit_path.exists() and "status=COMPLETED" in audit_path.read_text(
        encoding="utf-8"
    )
    reason_clean = args.reason.strip()
    if prior_completed and not reason_clean:
        logger.error(
            "REFUSING REPEATED TEST EVALUATION: test_eval_audit.log already records a completed "
            'run. Pass --reason "..." explaining what model/calibration/threshold changed.'
        )
        return 3

    data_hash = compute_splits_hash(paths.processed_dir)
    git_sha = get_git_commit(paths.root)
    ts = datetime.now(UTC).isoformat()
    reason_tag = f" | reason={reason_clean}" if reason_clean else ""
    with audit_path.open("a", encoding="utf-8") as f:
        f.write(f"{ts} | git={git_sha} | data_hash={data_hash} | status=STARTED{reason_tag}\n")

    splits = load_splits(paths.processed_dir)
    test_df = splits.test.reset_index(drop=True)
    labels = sorted(splits.train["product"].unique().tolist())

    model = load_sklearn_model(paths.models_dir / "baseline_tfidf_logreg.joblib")
    scaler = TemperatureScaler.load(paths.models_dir / "temperature_scaler.json")
    threshold = float(cfg["review_queue"]["confidence_threshold"])

    classes = list(model.classes_)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    x_test = test_df["text"].tolist()
    y_true = test_df["product"].to_numpy()
    y_true_idx = np.asarray([class_to_idx[c] for c in y_true], dtype=int)

    logits = model.decision_function(x_test)
    cal_probs = scaler.predict_proba(logits)
    pred_idx = np.argmax(cal_probs, axis=1)
    y_pred = np.asarray([classes[i] for i in pred_idx])
    confidences = cal_probs.max(axis=1)

    metrics = compute_classification_metrics(y_true, y_pred, labels=labels)
    uncal_stats = compute_calibration_stats(y_true_idx, softmax(logits), n_bins=10)
    cal_stats = compute_calibration_stats(y_true_idx, cal_probs, n_bins=10)
    test_rel_plot = plot_reliability_diagram(
        uncal_stats,
        cal_stats,
        scaler.temperature,
        paths.reports_dir / "test_reliability_curve.png",
    )

    artifacts = save_metrics_artifacts(
        metrics,
        paths.reports_dir,
        prefix="test",
        title="Final Model (TF-IDF + LogReg) — Locked Test (July 2026)",
    )

    # Review queue evaluation at frozen validation threshold
    auto_mask = confidences >= threshold
    n_auto = int(auto_mask.sum())
    auto_cov = round(n_auto / len(test_df), 4)
    human_share = round(1.0 - auto_cov, 4)
    auto_metrics = compute_classification_metrics(
        y_true[auto_mask], y_pred[auto_mask], labels=labels
    )

    # Fraud/scam issue subset on test
    fraud_mask = test_df["issue"].str.contains("fraud|scam|unauthor|identity", case=False, na=False)
    fraud_count = int(fraud_mask.sum())
    fraud_acc = round(float((y_true[fraud_mask] == y_pred[fraud_mask]).mean()), 4)
    fraud_review = round(float((confidences[fraud_mask] < threshold).mean()), 4)

    # Temporal breakdown within July test set (by week + by year_month)
    test_work = test_df.copy()
    test_work["pred"] = y_pred
    test_work["correct"] = test_work["product"] == test_work["pred"]
    test_work["conf"] = confidences
    test_work["week"] = pd.to_datetime(test_work["date_received"]).dt.to_period("W").astype(str)

    weekly_rows = []
    for wk, grp in test_work.groupby("week", sort=True):
        wk_metrics = compute_classification_metrics(
            grp["product"].tolist(), grp["pred"].tolist(), labels=labels
        )
        weekly_rows.append(
            {
                "period": wk,
                "count": len(grp),
                "accuracy": round(wk_metrics.accuracy, 4),
                "macro_f1": round(wk_metrics.macro_f1, 4),
                "weighted_f1": round(wk_metrics.weighted_f1, 4),
                "human_review_share": round(float((grp["conf"] < threshold).mean()), 4),
            }
        )
    weekly_df = pd.DataFrame(weekly_rows)
    weekly_df.to_csv(paths.reports_dir / "test_by_week.csv", index=False)

    # Load validation metrics for direct comparison
    phase2_val = json.loads((paths.reports_dir / "phase2_summary.json").read_text(encoding="utf-8"))
    phase4_val = json.loads((paths.reports_dir / "phase4_summary.json").read_text(encoding="utf-8"))
    val_baseline = next(
        r for r in phase2_val["results"] if r["model"] == "TF-IDF + LogReg (Time Split)"
    )

    summary = {
        "evaluated_at_utc": ts,
        "data_hash": data_hash,
        "test_rows": len(test_df),
        "test_date_range": [
            str(pd.to_datetime(test_df["date_received"]).min().date()),
            str(pd.to_datetime(test_df["date_received"]).max().date()),
        ],
        "overall": metrics.summary_dict(),
        "calibration": {
            "temperature": scaler.temperature,
            "ece": cal_stats.ece,
            "nll": cal_stats.nll,
            "brier": cal_stats.brier,
        },
        "review_queue": {
            "threshold": threshold,
            "auto_handled_count": n_auto,
            "human_review_count": len(test_df) - n_auto,
            "auto_coverage": auto_cov,
            "human_review_share": human_share,
            "auto_accuracy": round(auto_metrics.accuracy, 4),
            "auto_macro_f1": round(auto_metrics.macro_f1, 4),
        },
        "fraud_issue_subset": {
            "count": fraud_count,
            "accuracy": fraud_acc,
            "sent_to_human_review_share": fraud_review,
        },
        "val_vs_test_delta": {
            "accuracy_delta": round(metrics.accuracy - val_baseline["accuracy"], 4),
            "macro_f1_delta": round(metrics.macro_f1 - val_baseline["macro_f1"], 4),
            "weighted_f1_delta": round(metrics.weighted_f1 - val_baseline["weighted_f1"], 4),
            "ece_delta": round(cal_stats.ece - phase4_val["calibrated_oof"]["ece"], 4),
        },
        "weekly_breakdown": weekly_rows,
    }
    (paths.reports_dir / "phase5_test_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    with audit_path.open("a", encoding="utf-8") as f:
        f.write(
            f"{datetime.now(UTC).isoformat()} | git={git_sha} | data_hash={data_hash} | "
            f"status=COMPLETED | acc={metrics.accuracy:.4f} | macro_f1={metrics.macro_f1:.4f}{reason_tag}\n"
        )

    with start_mlflow_run(
        experiment_name="cfpb-complaint-classifier",
        run_name="phase5_final_test_evaluation",
        repo_root=paths.root,
        tags={"phase": "5", "split": "test", "data_hash": data_hash},
    ) as (mlflow, _):
        mlflow.log_params(
            {
                "model": "TF-IDF + LogisticRegression + TemperatureScaler",
                "temperature": round(scaler.temperature, 4),
                "review_threshold": threshold,
                "test_rows": len(test_df),
            }
        )
        mlflow.log_metrics(
            {
                **metrics.summary_dict(),
                "test_ece": cal_stats.ece,
                "test_nll": cal_stats.nll,
                "auto_coverage": auto_cov,
                "auto_accuracy": auto_metrics.accuracy,
            }
        )
        for art in (*artifacts.values(), test_rel_plot):
            mlflow.log_artifact(str(art))
        mlflow.log_artifact(str(paths.reports_dir / "test_by_week.csv"))
        mlflow.log_artifact(str(audit_path))

    logger.info("FINAL TEST EVALUATION -> %s | ECE=%.4f", metrics.summary_dict(), cal_stats.ece)
    logger.info(
        "Review queue (thr=%.2f): auto_cov=%.2f%% | auto_acc=%.2f%%",
        threshold,
        auto_cov * 100.0,
        auto_metrics.accuracy * 100.0,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
