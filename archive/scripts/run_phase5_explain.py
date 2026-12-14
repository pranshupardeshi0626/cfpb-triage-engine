"""Phase 5 CLI: Extract top n-grams per class, plot figure, and export 5 PII-masked worked examples."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from complaints.config import load_config, resolve_paths
from complaints.data.split import load_splits
from complaints.evaluation.calibration import TemperatureScaler
from complaints.evaluation.explain import (
    explain_prediction,
    extract_top_ngrams_per_class,
    plot_top_ngrams_per_class,
)
from complaints.features.text import mask_pii
from complaints.models.baseline import load_sklearn_model
from complaints.utils.logging import get_logger

logger = get_logger("phase5_explain")


def _write_worked_examples(
    out_path: Path,
    examples: list[dict],
) -> Path:
    lines = [
        "# Explainability Worked Examples (Validation: June 2026)",
        "",
        "Five real public CFPB validation narratives (`3` correct, `2` misclassified) with PII masked via `mask_pii()`.",
        "Contributions equal `tfidf_weight(term) * class_coef(term)` for the predicted product.",
        "",
    ]
    for i, ex in enumerate(examples, start=1):
        status = "CORRECT" if ex["correct"] else "WRONG"
        term_str = ", ".join(f"`{t['term']}` ({t['contribution']:+.3f})" for t in ex["terms"])
        lines.extend(
            [
                f"## Example {i} ({status}) — Complaint `{ex['complaint_id']}` (`{ex['date_received']}`)",
                f"- **True Product**: `{ex['true_product']}`",
                f"- **Predicted Product**: `{ex['predicted_product']}` | **Calibrated Confidence**: `{ex['confidence']:.4f}` | **Route**: `{ex['route']}`",
                f"- **Top Contributing Terms**: {term_str}",
                f"- **Narrative Snippet (PII-masked)**: {ex['snippet']}",
                "",
            ]
        )
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Phase 5 explainability tables, plot, and examples."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    paths = resolve_paths(cfg)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)

    model = load_sklearn_model(paths.models_dir / "baseline_tfidf_logreg.joblib")
    scaler = TemperatureScaler.load(paths.models_dir / "temperature_scaler.json")
    threshold = float(cfg["review_queue"]["confidence_threshold"])

    # 1. Global top n-grams table and figure
    ngrams_df = extract_top_ngrams_per_class(model, top_n=12)
    ngrams_csv = paths.reports_dir / "phase5_top_ngrams_per_class.csv"
    ngrams_df.to_csv(ngrams_csv, index=False)
    ngrams_png = plot_top_ngrams_per_class(
        ngrams_df, paths.reports_dir / "phase5_top_ngrams.png", top_n=8
    )
    logger.info("Saved global top n-grams to %s and %s", ngrams_csv, ngrams_png)

    # 2. 5 worked examples (3 correct across distinct classes, 2 wrong: 1 caught & 1 auto-routed)
    splits = load_splits(paths.processed_dir)
    val_df = splits.val.reset_index(drop=True)
    classes = list(model.classes_)
    logits = model.decision_function(val_df["text"].tolist())
    probs = scaler.predict_proba(logits)
    preds = np.asarray([classes[i] for i in np.argmax(probs, axis=1)])
    confs = probs.max(axis=1)

    correct_mask = preds == val_df["product"].to_numpy()
    wrong_mask = ~correct_mask

    chosen_indices: list[int] = []
    # Pick 3 correct across diverse major classes
    for target_cls in ("Mortgage", "Debt collection", "Credit card"):
        matches = np.where(
            correct_mask & (val_df["product"].to_numpy() == target_cls) & (confs >= 0.85)
        )[0]
        if len(matches) > 0:
            chosen_indices.append(int(matches[0]))

    # Pick 1 wrong caught by review queue and 1 wrong auto-routed
    wrong_caught = np.where(wrong_mask & (confs < threshold))[0]
    wrong_auto = np.where(wrong_mask & (confs >= threshold))[0]
    if len(wrong_caught) > 0:
        chosen_indices.append(int(wrong_caught[0]))
    if len(wrong_auto) > 0:
        chosen_indices.append(int(wrong_auto[0]))

    examples: list[dict] = []
    for idx in chosen_indices:
        row = val_df.iloc[idx]
        pred_cls = str(preds[idx])
        conf = float(confs[idx])
        terms = explain_prediction(model, str(row["text"]), pred_cls, top_n=5)
        snippet = mask_pii(str(row["text"]))[:380].strip()
        if len(str(row["text"])) > 380:
            snippet += "..."
        examples.append(
            {
                "complaint_id": str(row["complaint_id"]),
                "date_received": str(row["date_received"])[:10],
                "true_product": str(row["product"]),
                "predicted_product": pred_cls,
                "confidence": conf,
                "correct": bool(pred_cls == str(row["product"])),
                "route": "Human Review Queue" if conf < threshold else "Auto-Route",
                "terms": terms,
                "snippet": snippet,
            }
        )

    ex_md = _write_worked_examples(paths.reports_dir / "explain_examples.md", examples)
    logger.info("Saved 5 worked examples to %s", ex_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
