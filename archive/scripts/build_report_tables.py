"""Regenerate or verify markdown results tables in README.md and docs/MODEL_CARD.md from reports/."""

from __future__ import annotations

import argparse
import difflib
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from complaints.config import get_project_root
from complaints.utils.logging import get_logger

logger = get_logger("build_report_tables")


def _replace_marker_block(text: str, block_name: str, new_body: str) -> str:
    """Replace content between BEGIN/END AUTO-GENERATED marker comments."""
    pattern = re.compile(
        rf"(<!-- BEGIN AUTO-GENERATED: {re.escape(block_name)} -->\n)"
        r".*?"
        rf"(\n<!-- END AUTO-GENERATED: {re.escape(block_name)} -->)",
        flags=re.DOTALL,
    )
    if not pattern.search(text):
        raise ValueError(f"Missing marker block '{block_name}' in target markdown file.")
    return pattern.sub(lambda m: f"{m.group(1)}{new_body}{m.group(2)}", text, count=1)


def _format_val_model_comparison(reports_dir: Path) -> str:
    """Build the validation model-comparison markdown table from phase3 reports."""
    comp_df = pd.read_csv(reports_dir / "phase3_model_comparison.csv")
    phase3 = json.loads((reports_dir / "phase3_summary.json").read_text(encoding="utf-8"))
    trans = phase3["transformer"]

    lines = [
        "| Model | Accuracy | Macro-F1 | Weighted-F1 | Train Time | Latency (p50 / p95) | Est. Cost / 1k |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in comp_df.iterrows():
        name = str(row["model"])
        if "Majority" in name:
            display = "Majority Class (`DummyClassifier`)"
            lat = "—"
        elif "TF-IDF" in name:
            display = "**TF-IDF (1–2g) + LogReg (`balanced`)**"
            lat = f"**{row['latency_median_ms']:.2f} ms / {row['latency_p95_ms']:.2f} ms**"
        else:
            short_name = str(trans["model_name"]).split("/")[-1]
            display = (
                f"Transformer (`{short_name}`, CPU subset `{int(trans['train_rows_used']):,}` rows)"
            )
            lat = f"{row['latency_median_ms']:.2f} ms / {row['latency_p95_ms']:.2f} ms"

        cost = f"\\${float(row['est_cost_per_1k_usd']):.5f}".rstrip("0").rstrip(".")
        if cost == "\\$0":
            cost = "\\$0.00"
        if "TF-IDF" in name:
            lines.append(
                f"| {display} | **{row['accuracy']:.4f}** | **{row['macro_f1']:.4f}** | "
                f"**{row['weighted_f1']:.4f}** | **{row['train_time_sec']:.2f} s** | {lat} | **{cost}** |"
            )
        else:
            lines.append(
                f"| {display} | {row['accuracy']:.4f} | {row['macro_f1']:.4f} | "
                f"{row['weighted_f1']:.4f} | {row['train_time_sec']:.2f} s | {lat} | {cost} |"
            )
    return "\n".join(lines)


def _load_core_summaries(reports_dir: Path) -> dict[str, Any]:
    phase2 = json.loads((reports_dir / "phase2_summary.json").read_text(encoding="utf-8"))
    phase4 = json.loads((reports_dir / "phase4_summary.json").read_text(encoding="utf-8"))
    phase5 = json.loads((reports_dir / "phase5_test_summary.json").read_text(encoding="utf-8"))
    phase6 = json.loads((reports_dir / "phase6_latency_benchmark.json").read_text(encoding="utf-8"))
    val_baseline = next(
        r for r in phase2["results"] if r["model"] == "TF-IDF + LogReg (Time Split)"
    )
    return {
        "phase2": phase2,
        "val_baseline": val_baseline,
        "phase4": phase4,
        "phase5": phase5,
        "phase6": phase6,
    }


def _format_val_vs_test_table(summaries: dict[str, Any]) -> str:
    val = summaries["val_baseline"]
    p4 = summaries["phase4"]
    p5 = summaries["phase5"]
    rq_val = p4["review_queue"]
    rq_test = p5["review_queue"]
    delta = p5["val_vs_test_delta"]
    temp = p5["calibration"]["temperature"]

    rows = [
        "| Metric | Validation (Jun 2026) | Locked Test (Jul 2026) | Delta |",
        "|---|---:|---:|---:|",
        (
            f"| **Accuracy** | {val['accuracy']:.4f} | **{p5['overall']['accuracy']:.4f}** | "
            f"{delta['accuracy_delta']:+.4f} |"
        ),
        (
            f"| **Macro-F1** | {val['macro_f1']:.4f} | **{p5['overall']['macro_f1']:.4f}** | "
            f"{delta['macro_f1_delta']:+.4f} |"
        ),
        (
            f"| **Weighted-F1** | {val['weighted_f1']:.4f} | **{p5['overall']['weighted_f1']:.4f}** | "
            f"{delta['weighted_f1_delta']:+.4f} |"
        ),
        (
            f"| **Calibrated ECE** ($T={temp:.4f}$) | {p4['calibrated_oof']['ece']:.4f} | "
            f"**{p5['calibration']['ece']:.4f}** | {delta['ece_delta']:+.4f} |"
        ),
        (
            f"| **Auto-Routed Coverage** ($\\ge {rq_test['threshold']:.2f}$) | "
            f"{rq_val['auto_coverage'] * 100:.2f}% | "
            f"**{rq_test['auto_coverage'] * 100:.2f}%** "
            f"({rq_test['auto_handled_count']:,} / {p5['test_rows']:,}) | "
            f"{(rq_test['auto_coverage'] - rq_val['auto_coverage']) * 100:+.2f} pp |"
        ),
        (
            f"| **Human Review Share** ($< {rq_test['threshold']:.2f}$) | "
            f"{rq_val['human_review_share'] * 100:.2f}% | "
            f"**{rq_test['human_review_share'] * 100:.2f}%** "
            f"({rq_test['human_review_count']:,} / {p5['test_rows']:,}) | "
            f"{(rq_test['human_review_share'] - rq_val['human_review_share']) * 100:+.2f} pp |"
        ),
        (
            f"| **Auto-Routed Accuracy** | {rq_val['auto_accuracy'] * 100:.2f}% | "
            f"**{rq_test['auto_accuracy'] * 100:.2f}%** | "
            f"{(rq_test['auto_accuracy'] - rq_val['auto_accuracy']) * 100:+.2f} pp |"
        ),
        (
            f"| **Auto-Routed Macro-F1** | {rq_val['auto_macro_f1']:.4f} | "
            f"**{rq_test['auto_macro_f1']:.4f}** | "
            f"{rq_test['auto_macro_f1'] - rq_val['auto_macro_f1']:+.4f} |"
        ),
    ]
    return "\n".join(rows)


def _format_latency_bullets(summaries: dict[str, Any]) -> str:
    p6 = summaries["phase6"]
    pred = p6["predictor"]
    api = p6["fastapi_http"]
    return "\n".join(
        [
            f"*(Produced by `scripts/benchmark_latency.py` on `n = {p6['n_samples']}` validation complaints)*",
            f"- **`ComplaintPredictor.predict()`**: **{pred['median_ms']:.2f} ms** median, **{pred['p95_ms']:.2f} ms** p95 (**{pred['throughput_rps']:.1f} req/s**)",
            f"- **FastAPI `POST /predict` (`TestClient`)**: **{api['median_ms']:.2f} ms** median, **{api['p95_ms']:.2f} ms** p95 (**{api['throughput_rps']:.1f} req/s**)",
        ]
    )


def _format_model_card_perf(summaries: dict[str, Any], reports_dir: Path) -> str:
    val = summaries["val_baseline"]
    p4 = summaries["phase4"]
    p5 = summaries["phase5"]
    p6 = summaries["phase6"]
    rq_val = p4["review_queue"]
    rq_test = p5["review_queue"]
    fraud = p5["fraud_issue_subset"]
    phase1 = json.loads((reports_dir / "phase1_summary.json").read_text(encoding="utf-8"))
    val_rows = phase1["split_counts"]["val"]

    lines = [
        "| Split | Rows | Accuracy | Macro-F1 | Weighted-F1 | Calibrated ECE | Auto-Coverage ($\\ge 0.70$) | Auto-Accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| Validation (Jun 2026) | {val_rows:,} | {val['accuracy']:.4f} | {val['macro_f1']:.4f} | "
            f"{val['weighted_f1']:.4f} | {p4['calibrated_oof']['ece']:.4f} | "
            f"{rq_val['auto_coverage'] * 100:.2f}% | {rq_val['auto_accuracy'] * 100:.2f}% |"
        ),
        (
            f"| **Test (Jul 2026)** | **{p5['test_rows']:,}** | **{p5['overall']['accuracy']:.4f}** | "
            f"**{p5['overall']['macro_f1']:.4f}** | **{p5['overall']['weighted_f1']:.4f}** | "
            f"**{p5['calibration']['ece']:.4f}** | **{rq_test['auto_coverage'] * 100:.2f}%** | "
            f"**{rq_test['auto_accuracy'] * 100:.2f}%** |"
        ),
        "",
        (
            f"- **Latency (`ComplaintPredictor.predict()`)**: `{p6['predictor']['median_ms']:.2f} ms` median / "
            f"`{p6['predictor']['p95_ms']:.2f} ms` p95 (`{p6['predictor']['throughput_rps']:.1f} req/s`); "
            f"FastAPI `TestClient` `{p6['fastapi_http']['median_ms']:.2f} ms` median / `{p6['fastapi_http']['p95_ms']:.2f} ms` p95."
        ),
        (
            f"- **Fraud/Scam-issue subset on Test** (`{fraud['count']:,}` rows): "
            f"`{fraud['accuracy']:.4f}` accuracy, with `{fraud['sent_to_human_review_share'] * 100:.2f}%` routed to human review."
        ),
    ]
    return "\n".join(lines)


def _format_model_card_per_class(reports_dir: Path) -> str:
    df = pd.read_csv(reports_dir / "test_per_class.csv")
    lines = [
        "| Product | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in df.iterrows():
        lines.append(
            f"| {row['product']} | {row['precision']:.4f} | {row['recall']:.4f} | "
            f"{row['f1']:.4f} | {int(row['support']):,} |"
        )
    return "\n".join(lines)


def render_documents(repo_root: Path) -> dict[Path, tuple[str, str]]:
    """Compute (old_text, new_text) for README.md and docs/MODEL_CARD.md."""
    reports_dir = repo_root / "reports"
    summaries = _load_core_summaries(reports_dir)

    readme_path = repo_root / "README.md"
    readme_old = readme_path.read_text(encoding="utf-8")
    readme_new = _replace_marker_block(
        readme_old, "MODEL_COMPARISON", _format_val_model_comparison(reports_dir)
    )
    readme_new = _replace_marker_block(
        readme_new, "TEST_SUMMARY", _format_val_vs_test_table(summaries)
    )
    readme_new = _replace_marker_block(
        readme_new, "LATENCY_SUMMARY", _format_latency_bullets(summaries)
    )

    mc_path = repo_root / "docs" / "MODEL_CARD.md"
    mc_old = mc_path.read_text(encoding="utf-8")
    mc_new = _replace_marker_block(
        mc_old, "MODEL_CARD_PERF", _format_model_card_perf(summaries, reports_dir)
    )
    mc_new = _replace_marker_block(
        mc_new, "MODEL_CARD_PER_CLASS", _format_model_card_per_class(reports_dir)
    )

    return {
        readme_path: (readme_old, readme_new),
        mc_path: (mc_old, mc_new),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Regenerate or check markdown report tables against reports/."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail with exit code 1 if README.md or docs/MODEL_CARD.md differ from reports/.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = get_project_root()
    rendered = render_documents(repo_root)

    if args.check:
        drifted = False
        for path, (old_text, new_text) in rendered.items():
            if old_text != new_text:
                drifted = True
                diff = "".join(
                    difflib.unified_diff(
                        old_text.splitlines(keepends=True),
                        new_text.splitlines(keepends=True),
                        fromfile=f"{path.name} (current)",
                        tofile=f"{path.name} (from reports/)",
                    )
                )
                logger.error("Documentation drift detected in %s:\n%s", path.name, diff)
        if drifted:
            return 1
        logger.info("docs-check passed: README.md and docs/MODEL_CARD.md match reports/.")
        return 0

    for path, (old_text, new_text) in rendered.items():
        if old_text != new_text:
            path.write_text(new_text, encoding="utf-8")
            logger.info("Updated auto-generated tables in %s", path)
        else:
            logger.info("No changes needed in %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
