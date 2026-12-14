"""Phase 3 CLI: Statistical rigor (bootstrap CIs, learning curve, ablations, backtest, slices, dedup, lag)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from complaints.config import load_config, resolve_paths
from complaints.data.load import _discover_export_files, _read_single_export
from complaints.data.split import compute_splits_hash, load_splits
from complaints.evaluation.calibration import TemperatureScaler
from complaints.evaluation.metrics import compute_classification_metrics
from complaints.evaluation.rigor import (
    compute_bootstrap_cis,
    compute_exact_errors_caught,
    compute_paired_bootstrap_diff,
    evaluate_slice_table,
)
from complaints.features.text import clean_narrative, normalize_for_dedup
from complaints.models.baseline import build_tfidf_logreg_pipeline, load_sklearn_model
from complaints.utils.logging import get_logger
from complaints.utils.seed import set_seed

matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = get_logger("phase3_rigor")


def _stratified_fraction(df: pd.DataFrame, frac: float, seed: int) -> pd.DataFrame:
    if frac >= 0.999:
        return df.reset_index(drop=True)
    parts = [
        grp.sample(n=max(5, round(len(grp) * frac)), random_state=seed)
        for _, grp in df.groupby("product", sort=True)
    ]
    return (
        pd.concat(parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )


def _truncate_words(text: str, max_words: int) -> str:
    words = text.split()
    return " ".join(words[:max_words]) if len(words) > max_words else text


def _load_raw_mar_to_jul(raw_dir: Path, include_july: bool = False) -> pd.DataFrame:
    """Load only needed columns from raw CFPB exports (Mar-Jun, or Mar-Jul for lag check)."""
    usecols = ["Date received", "Product", "Consumer complaint narrative", "Complaint ID"]
    frames: list[pd.DataFrame] = []
    for display_name, path, member in _discover_export_files(raw_dir):
        if "August" in display_name:
            continue
        if not include_july and "July" in display_name:
            continue
        if member is None:
            df = pd.read_csv(path, usecols=usecols, low_memory=False)
        else:
            df = _read_single_export(path, member)[usecols]
        df = df.loc[
            df["Consumer complaint narrative"].notna()
            & (df["Consumer complaint narrative"].astype(str).str.strip() != "")
            & df["Product"].notna()
        ].copy()
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _clean_from_raw(
    raw_df: pd.DataFrame,
    normalize_redactions: bool,
    dedup_text: bool,
    min_words: int = 5,
) -> pd.DataFrame:
    work = raw_df.copy()
    work["date_received"] = pd.to_datetime(work["Date received"], errors="coerce")
    work = work.loc[work["date_received"].notna()].copy()
    work["complaint_id"] = work["Complaint ID"].astype(str).str.strip()
    work = work.sort_values(["date_received", "complaint_id"], kind="mergesort").reset_index(
        drop=True
    )
    work = work.drop_duplicates(subset=["complaint_id"], keep="first").reset_index(drop=True)
    work["text"] = (
        work["Consumer complaint narrative"]
        .astype(str)
        .map(
            lambda s: clean_narrative(s, normalize_redactions=normalize_redactions, lowercase=False)
        )
    )
    if dedup_text:
        work["_dedup_key"] = work["text"].map(normalize_for_dedup)
        work = work.drop_duplicates(subset=["_dedup_key"], keep="first").reset_index(drop=True)
    work["product"] = work["Product"].astype(str).str.strip()
    work = work.loc[work["text"].str.split().str.len() >= min_words].copy()
    work["year_month"] = work["date_received"].dt.to_period("M").astype(str)
    return work[["complaint_id", "date_received", "year_month", "product", "text"]].reset_index(
        drop=True
    )


def _plot_learning_curve(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(df["train_rows"], df["val_macro_f1"], marker="o", linewidth=2, label="Val Macro-F1")
    ax.plot(
        df["train_rows"],
        df["val_accuracy"],
        marker="s",
        linewidth=2,
        linestyle="--",
        label="Val Accuracy",
    )
    for _, row in df.iterrows():
        ax.annotate(
            f"{row['val_macro_f1']:.3f}",
            (row["train_rows"], row["val_macro_f1"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
        )
    ax.set_xlabel("Training Set Size (Stratified Rows)")
    ax.set_ylabel("Validation Score (June 2026)")
    ax.set_title("Learning Curve: TF-IDF + Balanced LogReg")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_slice_f1(slice_df: pd.DataFrame, out_path: Path) -> None:
    non_prod = slice_df[slice_df["slice_type"] != "product"].copy()
    fig, ax = plt.subplots(figsize=(9, 5.2))
    labels = [f"{r['slice_type']}: {r['slice_value']}" for _, r in non_prod.iterrows()]
    vals = non_prod["macro_f1_or_class_f1"].tolist()
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, vals, color="#2b6cb0")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Macro-F1 on Validation Slice")
    ax.set_title("June Validation Slice Macro-F1 (Week, Length, Redactions, Fraud Issue)")
    ax.set_xlim(0.55, 0.85)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 3 statistical rigor analyses on train/val."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse already-generated Phase 3 CSVs if present.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(cfg["project"]["random_seed"])
    set_seed(seed)
    paths = resolve_paths(cfg)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)

    splits = load_splits(paths.processed_dir)
    train_df = splits.train.reset_index(drop=True)
    val_df = splits.val.reset_index(drop=True)
    data_hash = compute_splits_hash(paths.processed_dir)
    labels = sorted(train_df["product"].unique().tolist())

    x_train = train_df["text"].tolist()
    y_train = train_df["product"].tolist()
    x_val = val_df["text"].tolist()
    y_val = val_df["product"].tolist()

    # Load saved TF-IDF + LogReg baseline & TemperatureScaler
    base_model = load_sklearn_model(paths.models_dir / "baseline_tfidf_logreg.joblib")
    scaler = TemperatureScaler.load(paths.models_dir / "temperature_scaler.json")
    threshold = float(cfg["review_queue"]["confidence_threshold"])

    val_logits = base_model.decision_function(x_val)
    val_probs = scaler.predict_proba(val_logits)
    val_classes = list(base_model.classes_)
    val_pred_logreg = np.asarray([val_classes[i] for i in np.argmax(val_probs, axis=1)])
    val_conf = val_probs.max(axis=1)

    # 1. Exact share of ALL validation errors caught
    logger.info("1/8 Computing exact errors caught across all %d validation rows...", len(val_df))
    exact_err = compute_exact_errors_caught(y_val, val_pred_logreg, val_conf, threshold=threshold)
    logger.info("Exact errors caught: %s", exact_err)

    # 2. Bootstrap CIs (1,000 resamples) for LogReg and Calibrated LinearSVC + paired diff
    ci_csv_path = paths.reports_dir / "phase3_bootstrap_ci.csv"
    if args.resume and ci_csv_path.exists():
        logger.info("2/8 Reusing %s", ci_csv_path.name)
        ci_rows = pd.read_csv(ci_csv_path).to_dict(orient="records")
    else:
        logger.info("2/8 Computing %d-resample bootstrap CIs...", args.n_bootstrap)
        ci_logreg = compute_bootstrap_cis(
            y_val, val_pred_logreg, labels=labels, n_resamples=args.n_bootstrap, seed=seed
        )

        b_cfg = cfg["baseline"]
        svc_vec = TfidfVectorizer(
            ngram_range=tuple(b_cfg["tfidf_ngram_range"]),
            max_features=int(b_cfg["tfidf_max_features"]),
            min_df=int(b_cfg["tfidf_min_df"]),
            sublinear_tf=bool(b_cfg["tfidf_sublinear_tf"]),
            strip_accents="unicode",
        )
        svc_pipe = Pipeline(
            [
                ("tfidf", svc_vec),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(C=1.0, class_weight="balanced", random_state=seed),
                        method="sigmoid",
                        cv=3,
                        n_jobs=3,
                    ),
                ),
            ]
        )
        svc_pipe.fit(x_train, y_train)
        val_pred_svc = svc_pipe.predict(x_val)
        ci_svc = compute_bootstrap_cis(
            y_val, val_pred_svc, labels=labels, n_resamples=args.n_bootstrap, seed=seed
        )
        paired_diff = compute_paired_bootstrap_diff(
            y_val,
            val_pred_logreg,
            val_pred_svc,
            labels=labels,
            n_resamples=args.n_bootstrap,
            seed=seed,
        )

        ci_rows = [
            {
                "model": "TF-IDF + LogReg (balanced)",
                "metric": "accuracy",
                "point": ci_logreg["accuracy"].point,
                "ci_95_low": ci_logreg["accuracy"].ci_low,
                "ci_95_high": ci_logreg["accuracy"].ci_high,
                "std": ci_logreg["accuracy"].std,
            },
            {
                "model": "TF-IDF + LogReg (balanced)",
                "metric": "macro_f1",
                "point": ci_logreg["macro_f1"].point,
                "ci_95_low": ci_logreg["macro_f1"].ci_low,
                "ci_95_high": ci_logreg["macro_f1"].ci_high,
                "std": ci_logreg["macro_f1"].std,
            },
            {
                "model": "TF-IDF + LinearSVC (Calibrated)",
                "metric": "accuracy",
                "point": ci_svc["accuracy"].point,
                "ci_95_low": ci_svc["accuracy"].ci_low,
                "ci_95_high": ci_svc["accuracy"].ci_high,
                "std": ci_svc["accuracy"].std,
            },
            {
                "model": "TF-IDF + LinearSVC (Calibrated)",
                "metric": "macro_f1",
                "point": ci_svc["macro_f1"].point,
                "ci_95_low": ci_svc["macro_f1"].ci_low,
                "ci_95_high": ci_svc["macro_f1"].ci_high,
                "std": ci_svc["macro_f1"].std,
            },
            {
                "model": "Paired Diff (LinearSVC - LogReg)",
                "metric": "accuracy_diff",
                "point": paired_diff["accuracy_diff"].point,
                "ci_95_low": paired_diff["accuracy_diff"].ci_low,
                "ci_95_high": paired_diff["accuracy_diff"].ci_high,
                "std": paired_diff["accuracy_diff"].std,
            },
            {
                "model": "Paired Diff (LinearSVC - LogReg)",
                "metric": "macro_f1_diff",
                "point": paired_diff["macro_f1_diff"].point,
                "ci_95_low": paired_diff["macro_f1_diff"].ci_low,
                "ci_95_high": paired_diff["macro_f1_diff"].ci_high,
                "std": paired_diff["macro_f1_diff"].std,
            },
        ]
        pd.DataFrame(ci_rows).to_csv(ci_csv_path, index=False)

        pc_ci_rows = []
        for lbl in labels:
            lr_c = ci_logreg["per_class_f1"][lbl]
            sv_c = ci_svc["per_class_f1"][lbl]
            pc_ci_rows.append(
                {
                    "product": lbl,
                    "logreg_f1": lr_c.point,
                    "logreg_ci_low": lr_c.ci_low,
                    "logreg_ci_high": lr_c.ci_high,
                    "linearsvc_f1": sv_c.point,
                    "linearsvc_ci_low": sv_c.ci_low,
                    "linearsvc_ci_high": sv_c.ci_high,
                }
            )
        pd.DataFrame(pc_ci_rows).to_csv(paths.reports_dir / "phase3_per_class_ci.csv", index=False)

    # 3. Learning curve (10%, 25%, 50%, 100%)
    lc_csv_path = paths.reports_dir / "phase3_learning_curve.csv"
    if args.resume and lc_csv_path.exists():
        logger.info("3/8 Reusing %s", lc_csv_path.name)
        lc_df = pd.read_csv(lc_csv_path)
        lc_rows = lc_df.to_dict(orient="records")
    else:
        logger.info("3/8 Computing learning curve (10%, 25%, 50%, 100%)...")
        lc_rows = []
        for frac in (0.10, 0.25, 0.50, 1.00):
            if frac == 1.00:
                m = compute_classification_metrics(y_val, val_pred_logreg, labels=labels)
                n_tr = len(train_df)
            else:
                sub = _stratified_fraction(train_df, frac, seed=seed)
                pipe = build_tfidf_logreg_pipeline(cfg)
                pipe.fit(sub["text"].tolist(), sub["product"].tolist())
                m = compute_classification_metrics(y_val, pipe.predict(x_val), labels=labels)
                n_tr = len(sub)
            lc_rows.append(
                {
                    "train_fraction": frac,
                    "train_rows": n_tr,
                    "val_accuracy": round(m.accuracy, 4),
                    "val_macro_f1": round(m.macro_f1, 4),
                    "val_weighted_f1": round(m.weighted_f1, 4),
                }
            )
        lc_df = pd.DataFrame(lc_rows)
        lc_df.to_csv(lc_csv_path, index=False)
        _plot_learning_curve(lc_df, paths.reports_dir / "phase3_learning_curve.png")

    # 4. Slice analysis on June validation
    slice_csv_path = paths.reports_dir / "phase3_slice_analysis.csv"
    if args.resume and slice_csv_path.exists():
        logger.info("4/8 Reusing %s", slice_csv_path.name)
    else:
        logger.info("4/8 Running validation slice analysis...")
        slice_df = evaluate_slice_table(
            val_df, val_pred_logreg, val_conf, labels=labels, threshold=threshold
        )
        slice_df.to_csv(slice_csv_path, index=False)
        _plot_slice_f1(slice_df, paths.reports_dir / "phase3_slice_f1.png")

    # 5. Rolling-origin backtest (Mar-Apr -> May; Mar-May -> Jun)
    jun_metrics = compute_classification_metrics(y_val, val_pred_logreg, labels=labels)
    rolling_csv_path = paths.reports_dir / "phase3_rolling_backtest.csv"
    if args.resume and rolling_csv_path.exists():
        logger.info("5/8 Reusing %s", rolling_csv_path.name)
        rolling_df = pd.read_csv(rolling_csv_path)
    else:
        logger.info("5/8 Running rolling-origin backtest (Mar-Apr -> May vs Mar-May -> Jun)...")
        mar_apr = train_df[train_df["year_month"].isin(["2026-03", "2026-04"])].reset_index(
            drop=True
        )
        may_df = train_df[train_df["year_month"] == "2026-05"].reset_index(drop=True)
        ro_pipe = build_tfidf_logreg_pipeline(cfg)
        ro_pipe.fit(mar_apr["text"].tolist(), mar_apr["product"].tolist())
        may_metrics = compute_classification_metrics(
            may_df["product"].tolist(), ro_pipe.predict(may_df["text"].tolist()), labels=labels
        )
        rolling_df = pd.DataFrame(
            [
                {
                    "fold": "Mar-Apr -> May 2026",
                    "train_rows": len(mar_apr),
                    "eval_rows": len(may_df),
                    "accuracy": round(may_metrics.accuracy, 4),
                    "macro_f1": round(may_metrics.macro_f1, 4),
                    "weighted_f1": round(may_metrics.weighted_f1, 4),
                },
                {
                    "fold": "Mar-May -> Jun 2026",
                    "train_rows": len(train_df),
                    "eval_rows": len(val_df),
                    "accuracy": round(jun_metrics.accuracy, 4),
                    "macro_f1": round(jun_metrics.macro_f1, 4),
                    "weighted_f1": round(jun_metrics.weighted_f1, 4),
                },
            ]
        )
        rolling_df.to_csv(rolling_csv_path, index=False)

    # 6. Ablations on validation (redaction norm, class_weight, ngram_range, max_text_length)
    ablations_csv_path = paths.reports_dir / "phase3_ablations.csv"
    raw_mar_jun: pd.DataFrame | None = None
    if args.resume and ablations_csv_path.exists():
        logger.info("6/8 Reusing %s", ablations_csv_path.name)
        ablation_rows = pd.read_csv(ablations_csv_path).to_dict(orient="records")
    else:
        logger.info(
            "6/8 Running validation ablations (length truncation, redactions, ngram, class_weight)..."
        )
        ablation_rows = [
            {
                "ablation": "Baseline (redaction_norm=True, balanced, 1-2g, full length)",
                "val_accuracy": round(jun_metrics.accuracy, 4),
                "val_macro_f1": round(jun_metrics.macro_f1, 4),
                "val_weighted_f1": round(jun_metrics.weighted_f1, 4),
                "delta_macro_f1": 0.0,
            }
        ]
        p2_tune = pd.read_csv(paths.reports_dir / "phase2_tuning_results.csv").set_index("trial")
        for trial_key, label_txt in (
            ("logreg_C2.0_w12_100k_df3_none", "class_weight=None (unweighted)"),
            ("logreg_C2.0_w11_100k_df3_bal", "ngram_range=(1, 1) (unigrams only)"),
            ("logreg_C2.0_w13_150k_df3_bal", "ngram_range=(1, 3), max_features=150k"),
        ):
            r = p2_tune.loc[trial_key]
            ablation_rows.append(
                {
                    "ablation": label_txt,
                    "val_accuracy": round(float(r["accuracy"]), 4),
                    "val_macro_f1": round(float(r["macro_f1"]), 4),
                    "val_weighted_f1": round(float(r["weighted_f1"]), 4),
                    "delta_macro_f1": round(float(r["macro_f1"]) - jun_metrics.macro_f1, 4),
                }
            )

        for max_w in (100, 250):
            tr_trunc = [_truncate_words(t, max_w) for t in x_train]
            va_trunc = [_truncate_words(t, max_w) for t in x_val]
            p_trunc = build_tfidf_logreg_pipeline(cfg)
            p_trunc.fit(tr_trunc, y_train)
            m_trunc = compute_classification_metrics(
                y_val, p_trunc.predict(va_trunc), labels=labels
            )
            ablation_rows.append(
                {
                    "ablation": f"max_text_length={max_w} words",
                    "val_accuracy": round(m_trunc.accuracy, 4),
                    "val_macro_f1": round(m_trunc.macro_f1, 4),
                    "val_weighted_f1": round(m_trunc.weighted_f1, 4),
                    "delta_macro_f1": round(m_trunc.macro_f1 - jun_metrics.macro_f1, 4),
                }
            )

        raw_mar_jun = _load_raw_mar_to_jul(paths.raw_data_dir, include_july=False)
        no_red_df = _clean_from_raw(raw_mar_jun, normalize_redactions=False, dedup_text=True)
        nr_tr = no_red_df[no_red_df["year_month"].isin(["2026-03", "2026-04", "2026-05"])]
        nr_va = no_red_df[no_red_df["year_month"] == "2026-06"]
        nr_pipe = build_tfidf_logreg_pipeline(cfg)
        nr_pipe.fit(nr_tr["text"].tolist(), nr_tr["product"].tolist())
        nr_m = compute_classification_metrics(
            nr_va["product"].tolist(), nr_pipe.predict(nr_va["text"].tolist()), labels=labels
        )
        ablation_rows.append(
            {
                "ablation": "normalize_redactions=False",
                "val_accuracy": round(nr_m.accuracy, 4),
                "val_macro_f1": round(nr_m.macro_f1, 4),
                "val_weighted_f1": round(nr_m.weighted_f1, 4),
                "delta_macro_f1": round(nr_m.macro_f1 - jun_metrics.macro_f1, 4),
            }
        )
        pd.DataFrame(ablation_rows).to_csv(ablations_csv_path, index=False)

    # 7. Deduplication scenario: keep template duplicates vs earliest-only dedup
    dedup_csv_path = paths.reports_dir / "phase3_dedup_comparison.csv"
    if args.resume and dedup_csv_path.exists():
        logger.info("7/8 Reusing %s", dedup_csv_path.name)
        dedup_comp = pd.read_csv(dedup_csv_path)
    else:
        logger.info("7/8 Running deduplication scenario (duplicates kept vs removed)...")
        if raw_mar_jun is None:
            raw_mar_jun = _load_raw_mar_to_jul(paths.raw_data_dir, include_july=False)
        dup_kept_df = _clean_from_raw(raw_mar_jun, normalize_redactions=True, dedup_text=False)
        dk_tr = dup_kept_df[dup_kept_df["year_month"].isin(["2026-03", "2026-04", "2026-05"])]
        dk_va = dup_kept_df[dup_kept_df["year_month"] == "2026-06"]
        dk_pipe = build_tfidf_logreg_pipeline(cfg)
        dk_pipe.fit(dk_tr["text"].tolist(), dk_tr["product"].tolist())
        dk_m = compute_classification_metrics(
            dk_va["product"].tolist(), dk_pipe.predict(dk_va["text"].tolist()), labels=labels
        )

        train_keys = set(dk_tr["text"].map(normalize_for_dedup))
        overlap_count = int(dk_va["text"].map(normalize_for_dedup).isin(train_keys).sum())
        dedup_comp = pd.DataFrame(
            [
                {
                    "scenario": "Earliest-duplicate removal (current pipeline)",
                    "train_rows": len(train_df),
                    "val_rows": len(val_df),
                    "cross_split_dup_val_rows": 0,
                    "val_accuracy": round(jun_metrics.accuracy, 4),
                    "val_macro_f1": round(jun_metrics.macro_f1, 4),
                    "val_weighted_f1": round(jun_metrics.weighted_f1, 4),
                },
                {
                    "scenario": "Duplicates kept (no narrative dedup)",
                    "train_rows": len(dk_tr),
                    "val_rows": len(dk_va),
                    "cross_split_dup_val_rows": overlap_count,
                    "val_accuracy": round(dk_m.accuracy, 4),
                    "val_macro_f1": round(dk_m.macro_f1, 4),
                    "val_weighted_f1": round(dk_m.weighted_f1, 4),
                },
            ]
        )
        dedup_comp.to_csv(dedup_csv_path, index=False)

    # 8. Publication-lag check: early (day 1-15) vs late (day 16-31) within each month (data distributions only)
    logger.info("8/8 Running publication-lag check (early vs late half of each month)...")
    cleaned_all = pd.read_parquet(paths.interim_dir / "cleaned_complaints.parquet")
    cleaned_all = cleaned_all[
        cleaned_all["year_month"].isin(["2026-03", "2026-04", "2026-05", "2026-06", "2026-07"])
    ].copy()
    cleaned_all["day"] = pd.to_datetime(cleaned_all["date_received"]).dt.day
    cleaned_all["half"] = np.where(cleaned_all["day"] <= 15, "early (day 1-15)", "late (day 16-31)")
    cleaned_all["word_count"] = cleaned_all["text"].astype(str).str.split().str.len()

    lag_rows = []
    for ym, grp_m in cleaned_all.groupby("year_month", sort=True):
        early_shares = grp_m[grp_m["half"] == "early (day 1-15)"]["product"].value_counts(
            normalize=True
        )
        late_shares = grp_m[grp_m["half"] == "late (day 16-31)"]["product"].value_counts(
            normalize=True
        )
        tvd = 0.5 * sum(
            abs(float(early_shares.get(lbl, 0.0)) - float(late_shares.get(lbl, 0.0)))
            for lbl in labels
        )
        for half_name, grp_h in grp_m.groupby("half", sort=True):
            shares = grp_h["product"].value_counts(normalize=True) * 100.0
            lag_rows.append(
                {
                    "year_month": ym,
                    "half": half_name,
                    "count": len(grp_h),
                    "max_day": int(grp_h["day"].max()),
                    "median_words": round(float(grp_h["word_count"].median()), 1),
                    "mean_words": round(float(grp_h["word_count"].mean()), 1),
                    "debt_collection_pct": round(float(shares.get("Debt collection", 0.0)), 2),
                    "checking_pct": round(float(shares.get("Checking or savings account", 0.0)), 2),
                    "credit_card_pct": round(float(shares.get("Credit card", 0.0)), 2),
                    "early_vs_late_tvd": round(tvd, 4),
                }
            )
    pd.DataFrame(lag_rows).to_csv(paths.reports_dir / "phase3_publication_lag.csv", index=False)

    summary = {
        "data_hash": data_hash,
        "exact_errors_caught": exact_err,
        "bootstrap_ci": ci_rows,
        "learning_curve": lc_rows,
        "rolling_backtest": rolling_df.to_dict(orient="records"),
        "ablations": ablation_rows,
        "dedup_comparison": dedup_comp.to_dict(orient="records"),
    }
    (paths.reports_dir / "phase3_rigor_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info("Phase 3 statistical rigor complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
