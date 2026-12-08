"""Phase 7 CLI: Run drift diagnostics comparing Train (Mar-May) vs Val (Jun) & Test (Jul)."""

from __future__ import annotations

import argparse
import json

import numpy as np

from complaints.config import load_config, resolve_paths
from complaints.data.split import load_splits
from complaints.evaluation.calibration import TemperatureScaler
from complaints.models.baseline import load_sklearn_model
from complaints.monitoring.drift import compute_oov_token_rate, evaluate_drift
from complaints.utils.logging import get_logger

logger = get_logger("check_drift")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute PSI, length drift, and OOV rate.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    paths = resolve_paths(cfg)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)

    splits = load_splits(paths.processed_dir)
    model = load_sklearn_model(paths.models_dir / "baseline_tfidf_logreg.joblib")
    scaler = TemperatureScaler.load(paths.models_dir / "temperature_scaler.json")
    threshold = float(cfg["review_queue"]["confidence_threshold"])

    classes = list(model.classes_)
    vocab = model.named_steps["tfidf"].vocabulary_

    def _score(texts: list[str]) -> tuple[list[str], np.ndarray]:
        logits = model.decision_function(texts)
        probs = scaler.predict_proba(logits)
        preds = [classes[int(i)] for i in np.argmax(probs, axis=1)]
        confs = probs.max(axis=1)
        return preds, confs

    train_texts = splits.train["text"].tolist()
    val_texts = splits.val["text"].tolist()
    test_texts = splits.test["text"].tolist()

    tr_preds, tr_confs = _score(train_texts)
    va_preds, va_confs = _score(val_texts)
    te_preds, te_confs = _score(test_texts)

    train_oov = compute_oov_token_rate(train_texts, vocab)

    val_report = evaluate_drift(
        ref_texts=train_texts,
        ref_pred_labels=tr_preds,
        ref_confidences=tr_confs,
        tgt_texts=val_texts,
        tgt_pred_labels=va_preds,
        tgt_confidences=va_confs,
        classes=classes,
        vocabulary=vocab,
        review_threshold=threshold,
        ref_true_labels=splits.train["product"].tolist(),
        tgt_true_labels=splits.val["product"].tolist(),
        reference_name="train (Mar-May)",
        target_name="val (Jun)",
    )

    val_vs_test_report = evaluate_drift(
        ref_texts=val_texts,
        ref_pred_labels=va_preds,
        ref_confidences=va_confs,
        tgt_texts=test_texts,
        tgt_pred_labels=te_preds,
        tgt_confidences=te_confs,
        classes=classes,
        vocabulary=vocab,
        review_threshold=threshold,
        ref_true_labels=splits.val["product"].tolist(),
        tgt_true_labels=splits.test["product"].tolist(),
        reference_name="val (Jun)",
        target_name="test (Jul)",
    )

    test_report = evaluate_drift(
        ref_texts=train_texts,
        ref_pred_labels=tr_preds,
        ref_confidences=tr_confs,
        tgt_texts=test_texts,
        tgt_pred_labels=te_preds,
        tgt_confidences=te_confs,
        classes=classes,
        vocabulary=vocab,
        review_threshold=threshold,
        ref_true_labels=splits.train["product"].tolist(),
        tgt_true_labels=splits.test["product"].tolist(),
        reference_name="train (Mar-May)",
        target_name="test (Jul)",
    )

    test_report.per_class_table.to_csv(
        paths.reports_dir / "phase7_drift_class_psi.csv", index=False
    )

    payload = {
        "train_oov_token_rate": train_oov,
        "train_vs_val": {
            "predicted_class_psi": val_report.predicted_class_psi,
            "true_class_psi": val_report.true_class_psi,
            "text_length_psi": val_report.text_length_psi,
            "oov_token_rate": val_report.oov_token_rate,
            "ref_review_rate": val_report.ref_review_rate,
            "target_review_rate": val_report.target_review_rate,
            "retrain_alert": val_report.retrain_alert,
            "alert_reasons": val_report.alert_reasons,
        },
        "val_vs_test": {
            "predicted_class_psi": val_vs_test_report.predicted_class_psi,
            "true_class_psi": val_vs_test_report.true_class_psi,
            "text_length_psi": val_vs_test_report.text_length_psi,
            "oov_token_rate": val_vs_test_report.oov_token_rate,
            "ref_review_rate": val_vs_test_report.ref_review_rate,
            "target_review_rate": val_vs_test_report.target_review_rate,
            "retrain_alert": val_vs_test_report.retrain_alert,
            "alert_reasons": val_vs_test_report.alert_reasons,
        },
        "train_vs_test": {
            "predicted_class_psi": test_report.predicted_class_psi,
            "true_class_psi": test_report.true_class_psi,
            "text_length_psi": test_report.text_length_psi,
            "oov_token_rate": test_report.oov_token_rate,
            "ref_review_rate": test_report.ref_review_rate,
            "target_review_rate": test_report.target_review_rate,
            "retrain_alert": test_report.retrain_alert,
            "alert_reasons": test_report.alert_reasons,
        },
    }
    (paths.reports_dir / "phase7_drift_report.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    logger.info("Train vs Val Drift -> %s", payload["train_vs_val"])
    logger.info("Val vs Test Drift -> %s", payload["val_vs_test"])
    logger.info("Train vs Test Drift -> %s", payload["train_vs_test"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
