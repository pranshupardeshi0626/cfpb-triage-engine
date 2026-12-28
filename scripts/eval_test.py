"""Guarded, logged evaluation on the held-out July test split."""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.tools import check_regulatory_triggers
from src.calibrate import compute_calibration_stats, load_temperature, softmax
from src.data import load_config
from src.evaluate import compute_metrics, save_confusion_matrix
from src.model import get_git_commit, load_artifact


def parse_args() -> argparse.Namespace:
    """Require explicit confirmation and a written audit reason before running test eval."""
    parser = argparse.ArgumentParser(description="Evaluate final frozen model on test split.")
    parser.add_argument("--confirm-final-test", action="store_true", help="Confirm test run.")
    parser.add_argument("--reason", type=str, required=True, help="Reason logged to audit trail.")
    return parser.parse_args()


def main() -> None:
    """Score test.parquet, save test_metrics.json, and append to test_eval_audit.log."""
    args = parse_args()
    if not args.confirm_final_test:
        raise SystemExit("Aborted: pass --confirm-final-test only after final approval.")

    config = load_config("configs/config.yaml")
    test_df = pd.read_parquet(Path(config["paths"]["processed_dir"]) / "test.parquet")
    models_dir = Path(config["paths"]["models_dir"])
    reports_dir = Path(config["paths"]["reports_dir"])

    model = load_artifact(models_dir / "baseline_tfidf_logreg.joblib")
    temperature = load_temperature(models_dir / "temperature_scaler.json")
    classes = list(model.classes_)

    y_true = test_df["product"].to_numpy()
    y_pred = model.predict(test_df["text"])
    metrics = compute_metrics(y_true, y_pred, classes)
    probs = softmax(model.decision_function(test_df["text"]) / temperature)
    y_idx = np.array([classes.index(label) for label in y_true])
    cal_stats = compute_calibration_stats(y_idx, probs)

    threshold = config["review_threshold"]
    auto_mask = probs.max(axis=1) >= threshold
    # The app also sends complaints that mention a risk term to a person.
    keywords = config["agent"]["escalation_keywords"]
    risky = np.array([bool(check_regulatory_triggers(t, keywords)) for t in test_df["text"]])
    app_mask = auto_mask & ~risky
    metrics["per_class"].to_csv(reports_dir / "test_per_class.csv", index=False)
    result = {
        "rows": len(test_df),
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "ece": cal_stats["ece"],
        "auto_coverage": round(float(auto_mask.mean()), 4),
        "auto_accuracy": round(float((y_pred[auto_mask] == y_true[auto_mask]).mean()), 4),
        "app_auto_coverage": round(float(app_mask.mean()), 4),
        "app_auto_accuracy": round(float((y_pred[app_mask] == y_true[app_mask]).mean()), 4),
        "per_class": metrics["per_class"].to_dict(orient="records"),
    }
    (reports_dir / "test_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    save_confusion_matrix(
        np.array(metrics["confusion_matrix"]),
        classes,
        reports_dir,
        "test",
        "Test Confusion Matrix (July 2026, Row-Normalized)",
    )
    audit_line = (
        f"{datetime.now(UTC).isoformat()} | commit={get_git_commit()} | reason={args.reason} | "
        f"acc={result['accuracy']} | macro_f1={result['macro_f1']} | ece={result['ece']}\n"
    )
    with (reports_dir / "test_eval_audit.log").open("a", encoding="utf-8") as handle:
        handle.write(audit_line)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
