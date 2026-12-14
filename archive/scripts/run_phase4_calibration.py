"""Phase 4 CLI: Compare calibration methods, margin vs threshold rules, and cost sensitivity on validation."""

from __future__ import annotations

import argparse
import json

import matplotlib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from complaints.config import load_config, resolve_paths
from complaints.data.split import compute_splits_hash, load_splits
from complaints.evaluation.calibration import (
    IsotonicCalibrator,
    TemperatureScaler,
    VectorScaler,
    bootstrap_ece_ci,
    compute_calibration_stats,
    plot_calibration_comparison,
    softmax,
)
from complaints.evaluation.review_queue import (
    compute_margin_scores,
    evaluate_cost_curve,
    evaluate_margin_thresholds,
    evaluate_review_thresholds,
    plot_cost_vs_threshold,
)
from complaints.models.baseline import load_sklearn_model
from complaints.utils.logging import get_logger
from complaints.utils.seed import set_seed

matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = get_logger("phase4_calibration")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 4 calibration & review queue comparison."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(cfg["project"]["random_seed"])
    set_seed(seed)
    paths = resolve_paths(cfg)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)

    splits = load_splits(paths.processed_dir)
    val_df = splits.val.reset_index(drop=True)
    data_hash = compute_splits_hash(paths.processed_dir)

    model = load_sklearn_model(paths.models_dir / "baseline_tfidf_logreg.joblib")
    classes: list[str] = list(model.classes_)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    x_val = val_df["text"].tolist()
    y_val_str = val_df["product"].to_numpy()
    y_val_idx = np.asarray([class_to_idx[c] for c in y_val_str], dtype=int)

    logger.info("Computing validation logits on %d rows...", len(x_val))
    logits = model.decision_function(x_val)
    uncal_probs = softmax(logits)
    y_pred_str = np.asarray([classes[i] for i in np.argmax(uncal_probs, axis=1)])

    # 1. 5-fold stratified OOF cross-fitting across calibration methods
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    temp_oof = np.zeros_like(uncal_probs)
    vec_oof = np.zeros_like(uncal_probs)
    iso_oof = np.zeros_like(uncal_probs)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(logits, y_val_idx), start=1):
        logger.info("Cross-fitting calibrators fold %d/5...", fold)
        ts = TemperatureScaler().fit(logits[tr_idx], y_val_idx[tr_idx])
        temp_oof[va_idx] = ts.predict_proba(logits[va_idx])

        vs = VectorScaler().fit(logits[tr_idx], y_val_idx[tr_idx])
        vec_oof[va_idx] = vs.predict_proba(logits[va_idx])

        iso = IsotonicCalibrator().fit(uncal_probs[tr_idx], y_val_idx[tr_idx])
        iso_oof[va_idx] = iso.predict_proba(uncal_probs[va_idx])

    methods = [
        ("Uncalibrated", uncal_probs),
        ("Temperature Scaling (1-param)", temp_oof),
        ("Vector Scaling (Per-Class, 22-param)", vec_oof),
        ("Isotonic Calibration (OvR)", iso_oof),
    ]

    comp_rows = []
    bin_rows = []
    curves = []
    for name, probs in methods:
        stats = compute_calibration_stats(y_val_idx, probs, n_bins=10)
        ece_pt, ece_lo, ece_hi = bootstrap_ece_ci(
            y_val_idx, probs, n_bins=10, n_resamples=args.n_bootstrap, seed=seed
        )
        top1_acc = float((np.argmax(probs, axis=1) == y_val_idx).mean())
        comp_rows.append(
            {
                "method": name,
                "accuracy": round(top1_acc, 4),
                "ece": stats.ece,
                "ece_95_ci_low": ece_lo,
                "ece_95_ci_high": ece_hi,
                "nll": stats.nll,
                "brier": stats.brier,
                "mean_confidence": round(float(probs.max(axis=1).mean()), 4),
            }
        )
        curves.append((name, stats))
        for b_i in range(len(stats.bin_counts)):
            bin_rows.append(
                {
                    "method": name,
                    "bin_idx": b_i,
                    "count": stats.bin_counts[b_i],
                    "mean_confidence": round(stats.bin_confidences[b_i], 4),
                    "empirical_accuracy": round(stats.bin_accuracies[b_i], 4),
                    "gap_acc_minus_conf": round(
                        stats.bin_accuracies[b_i] - stats.bin_confidences[b_i], 4
                    ),
                }
            )

    pd.DataFrame(comp_rows).to_csv(
        paths.reports_dir / "phase4_calibration_comparison.csv", index=False
    )
    pd.DataFrame(bin_rows).to_csv(paths.reports_dir / "phase4_calibration_bins.csv", index=False)
    plot_calibration_comparison(
        curves,
        paths.reports_dir / "phase4_calibration_comparison.png",
        title="Calibration Comparison (5-Fold OOF Validation, Jun 2026)",
    )

    # 2. Margin-based review rule (top1 - top2) vs max-confidence threshold rule
    temp_conf = temp_oof.max(axis=1)
    temp_margin = compute_margin_scores(temp_oof)

    thr_df = evaluate_review_thresholds(y_val_str, y_pred_str, temp_conf)
    thr_df.insert(0, "rule", "max_confidence_threshold")
    margin_df = evaluate_margin_thresholds(y_val_str, y_pred_str, temp_margin)
    combined_rules_df = pd.concat([thr_df, margin_df], ignore_index=True)
    combined_rules_df.to_csv(paths.reports_dir / "phase4_margin_vs_threshold.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.plot(
        thr_df["auto_coverage"] * 100.0,
        thr_df["auto_accuracy"] * 100.0,
        marker="o",
        linewidth=2,
        label="Max-Confidence Rule (p1 >= thr)",
    )
    ax.plot(
        margin_df["auto_coverage"] * 100.0,
        margin_df["auto_accuracy"] * 100.0,
        marker="^",
        linewidth=2,
        linestyle="--",
        label="Margin Rule (p1 - p2 >= thr)",
    )
    ax.set_xlabel("Auto-Handled Coverage (%)")
    ax.set_ylabel("Auto-Handled Accuracy (%)")
    ax.set_title("Max-Confidence vs. Margin Review Rule (Validation OOF)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(paths.reports_dir / "phase4_margin_vs_threshold.png", dpi=180)
    plt.close(fig)

    # 3. Cost-based threshold chooser & sensitivity analysis
    rq_cfg = cfg["review_queue"]
    cost_review = float(rq_cfg.get("cost_per_human_review_usd", 3.00))
    cost_misroute = float(rq_cfg.get("cost_per_misrouted_complaint_usd", 10.00))
    configured_thr = float(rq_cfg["confidence_threshold"])

    cost_df = evaluate_cost_curve(y_val_str, y_pred_str, temp_conf, cost_review, cost_misroute)
    opt_row = cost_df.sort_values("expected_cost_per_1k_usd").iloc[0]
    optimal_thr = float(opt_row["threshold"])
    plot_cost_vs_threshold(
        cost_df,
        optimal_threshold=optimal_thr,
        configured_threshold=configured_thr,
        cost_review_usd=cost_review,
        cost_misroute_usd=cost_misroute,
        output_path=paths.reports_dir / "phase4_cost_vs_threshold.png",
    )

    # Sensitivity grid across assumed (review_cost, misroute_cost) pairs
    sens_rows = []
    for c_rev in (1.50, 2.50, 3.00, 4.00):
        for c_mis in (10.00, 15.00, 25.00, 50.00):
            sdf = evaluate_cost_curve(y_val_str, y_pred_str, temp_conf, c_rev, c_mis)
            best = sdf.sort_values("expected_cost_per_1k_usd").iloc[0]
            at_70 = sdf.loc[sdf["threshold"] == configured_thr].iloc[0]
            sens_rows.append(
                {
                    "assumed_review_cost_usd": c_rev,
                    "assumed_misroute_cost_usd": c_mis,
                    "cost_ratio_misroute_to_review": round(c_mis / c_rev, 2),
                    "theoretical_bayes_threshold": round(1.0 - (c_rev / c_mis), 2),
                    "optimal_threshold": float(best["threshold"]),
                    "optimal_auto_coverage": float(best["auto_coverage"]),
                    "optimal_cost_per_1k_usd": float(best["expected_cost_per_1k_usd"]),
                    "cost_at_0.70_per_1k_usd": float(at_70["expected_cost_per_1k_usd"]),
                }
            )
    pd.DataFrame(sens_rows).to_csv(paths.reports_dir / "phase4_cost_sensitivity.csv", index=False)

    summary = {
        "data_hash": data_hash,
        "calibration_comparison": comp_rows,
        "cost_config": {
            "cost_per_human_review_usd": cost_review,
            "cost_per_misrouted_complaint_usd": cost_misroute,
            "configured_threshold": configured_thr,
            "cost_optimal_threshold": optimal_thr,
            "note": "Assumed operational unit costs for sensitivity analysis, not accounting figures.",
        },
        "cost_curve": cost_df.to_dict(orient="records"),
    }
    (paths.reports_dir / "phase4_rigor_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info("Phase 4 calibration & cost analysis complete. Cost-optimal thr=%.2f", optimal_thr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
