"""Phase 1 CLI: load, clean, deduplicate, split, validate, and summarize CFPB data."""

from __future__ import annotations

import argparse
import json

import pandas as pd

from complaints.config import load_config, resolve_paths
from complaints.data.clean import clean_complaints
from complaints.data.load import load_raw_exports, summaries_to_dict
from complaints.data.split import compute_splits_hash, save_splits, split_by_date
from complaints.data.validate import validate_splits
from complaints.utils.logging import get_logger
from complaints.utils.seed import set_seed

logger = get_logger("prepare_data")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare CFPB complaint splits.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with non-zero code if validation reports errors.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg["project"]["random_seed"]))
    paths = resolve_paths(cfg)

    paths.interim_dir.mkdir(parents=True, exist_ok=True)
    paths.processed_dir.mkdir(parents=True, exist_ok=True)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load raw exports (.csv or .zip)
    raw_df, file_summaries = load_raw_exports(
        paths.raw_data_dir,
        date_col=cfg["columns"]["date"],
        text_col=cfg["columns"]["text"],
    )

    # 2. Clean, normalize redactions, strip leakage columns, and deduplicate
    cleaned_df, clean_stats = clean_complaints(raw_df, cfg)
    interim_path = paths.interim_dir / "cleaned_complaints.parquet"
    cleaned_df.to_parquet(interim_path, index=False)
    logger.info("Saved cleaned dataset (%d rows) to %s", len(cleaned_df), interim_path)

    # 3. Month-by-month product distribution & share
    monthly_counts = pd.crosstab(cleaned_df["product"], cleaned_df["year_month"])
    monthly_counts["Total"] = monthly_counts.sum(axis=1)
    monthly_counts = monthly_counts.sort_values("Total", ascending=False)
    monthly_counts.to_csv(paths.reports_dir / "phase1_monthly_product_counts.csv")

    monthly_share = (
        pd.crosstab(cleaned_df["product"], cleaned_df["year_month"], normalize="columns")
        .mul(100.0)
        .round(2)
    )
    monthly_share.to_csv(paths.reports_dir / "phase1_monthly_product_share_pct.csv")

    # 4. Split by configured dates & persist
    splits = split_by_date(cleaned_df, cfg)
    save_splits(splits, paths.processed_dir)
    data_hash = compute_splits_hash(paths.processed_dir)

    # 5. Validate configured splits
    min_words = int(cfg["text_cleaning"].get("min_words", 5))
    report = validate_splits(splits, min_words=min_words, require_all_labels_in_test=True)

    # Per-split product breakdown
    split_product_counts = (
        pd.DataFrame(
            {
                "train": splits.train["product"].value_counts(),
                "val": splits.val["product"].value_counts(),
                "test": splits.test["product"].value_counts(),
            }
        )
        .fillna(0)
        .astype(int)
    )
    split_product_counts["total"] = split_product_counts.sum(axis=1)
    split_product_counts = split_product_counts.sort_values("train", ascending=False)
    split_product_counts.to_csv(paths.reports_dir / "phase1_split_product_counts.csv")

    # Save structured summary for DATA_CARD & reproducibility
    summary_payload = {
        "data_hash": data_hash,
        "files": summaries_to_dict(file_summaries),
        "cleaning": clean_stats.__dict__,
        "configured_splits": cfg["splits"],
        "split_counts": {
            "train": len(splits.train),
            "val": len(splits.val),
            "test": len(splits.test),
        },
        "validation": {
            "passed": report.passed,
            "errors": report.errors,
            "warnings": report.warnings,
            "summary": report.summary,
        },
    }
    summary_path = paths.reports_dir / "phase1_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    logger.info(
        "Validation passed=%s | errors=%s | warnings=%s",
        report.passed,
        report.errors,
        report.warnings,
    )
    logger.info("Processed splits hash: %s", data_hash)

    if args.strict and not report.passed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
