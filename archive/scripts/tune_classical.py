"""Phase 2 CLI: Validation-only classical tuning, alternative models, and Rule 3 comparison."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from typing import Any

# isort: off
# Import torch before numpy/pandas/sklearn on Windows to avoid c10.dll initialization error
import torch  # noqa: F401
# isort: on

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from complaints.config import load_config, resolve_paths
from complaints.data.split import compute_splits_hash, load_splits
from complaints.evaluation.metrics import compute_classification_metrics
from complaints.models.baseline import (
    build_tfidf_vectorizer,
    encode_sentence_embeddings,
)
from complaints.utils.logging import get_logger
from complaints.utils.seed import set_seed
from complaints.utils.tracking import start_mlflow_run

logger = get_logger("tune_classical")

HOURLY_CPU_USD = 0.05  # Assumed 2-vCPU small serving instance (~$0.05/hr)


@dataclass(frozen=True)
class VectorizerSpec:
    """TF-IDF vectorizer configuration."""

    name: str
    ngram_range: tuple[int, int]
    max_features: int
    min_df: int
    use_char_ngrams: bool = False
    char_ngram_range: tuple[int, int] = (3, 5)
    char_max_features: int = 60000
    char_min_df: int = 5


@dataclass(frozen=True)
class LogRegTrialSpec:
    """Hyperparameter trial for TF-IDF + LogisticRegression."""

    trial_name: str
    vec_spec: VectorizerSpec
    c: float
    class_weight: str | None
    max_iter: int = 1000
    tol: float = 1e-4


def estimate_cost_per_1k_usd(latency_median_ms: float, hourly_usd: float = HOURLY_CPU_USD) -> float:
    """Estimate compute cost ($) per 1,000 single predictions on a small CPU container."""
    hours_per_1k = (latency_median_ms / 1000.0) * 1000.0 / 3600.0
    return round(hours_per_1k * hourly_usd, 6)


def _measure_pipeline_latency(
    pipe: Pipeline, texts: list[str], n_samples: int = 200
) -> tuple[float, float]:
    subset = texts[: min(n_samples, len(texts))]
    pipe.predict_proba([subset[0]])
    lats: list[float] = []
    for txt in subset:
        t0 = time.perf_counter()
        pipe.predict_proba([txt])
        lats.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(lats)
    return round(float(np.median(arr)), 3), round(float(np.percentile(arr, 95)), 3)


def _measure_minilm_latency(
    clf: LogisticRegression,
    texts: list[str],
    model_name: str,
    max_length: int,
    n_samples: int = 40,
) -> tuple[float, float]:
    subset = texts[: min(n_samples, len(texts))]
    # Warmup
    emb0 = encode_sentence_embeddings(
        [subset[0]], model_name=model_name, max_length=max_length, batch_size=1
    )
    clf.predict_proba(emb0)
    lats: list[float] = []
    for txt in subset:
        t0 = time.perf_counter()
        emb = encode_sentence_embeddings(
            [txt], model_name=model_name, max_length=max_length, batch_size=1
        )
        clf.predict_proba(emb)
        lats.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(lats)
    return round(float(np.median(arr)), 3), round(float(np.percentile(arr, 95)), 3)


def _stratified_sample(df: pd.DataFrame, max_rows: int, seed: int) -> pd.DataFrame:
    if len(df) <= max_rows:
        return df.reset_index(drop=True)
    counts = df["product"].value_counts()
    frac = max_rows / len(df)
    parts = [
        df[df["product"] == lbl].sample(n=min(cnt, max(20, round(cnt * frac))), random_state=seed)
        for lbl, cnt in counts.items()
    ]
    out = pd.concat(parts, ignore_index=True)
    if len(out) > max_rows:
        out = out.sample(n=max_rows, random_state=seed)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _cfg_for_vec(base_cfg: dict[str, Any], spec: VectorizerSpec) -> dict[str, Any]:
    return {
        "project": base_cfg["project"],
        "baseline": {
            "tfidf_ngram_range": list(spec.ngram_range),
            "tfidf_max_features": spec.max_features,
            "tfidf_min_df": spec.min_df,
            "tfidf_sublinear_tf": True,
            "use_char_ngrams": spec.use_char_ngrams,
            "char_ngram_range": list(spec.char_ngram_range),
            "char_max_features": spec.char_max_features,
            "char_min_df": spec.char_min_df,
        },
    }


def _per_class_f1_dict(per_class_df: pd.DataFrame) -> dict[str, float]:
    return {str(r["product"]): round(float(r["f1"]), 4) for _, r in per_class_df.iterrows()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 2 validation tuning and model comparison."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--minilm-train-rows", type=int, default=10000)
    parser.add_argument(
        "--reuse-tuning-csv",
        action="store_true",
        help="Reuse existing reports/phase2_tuning_results.csv trials and run alternative models.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(cfg["project"]["random_seed"])
    set_seed(seed)
    paths = resolve_paths(cfg)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    paths.interim_dir.mkdir(parents=True, exist_ok=True)

    splits = load_splits(paths.processed_dir)
    train_df = splits.train
    val_df = splits.val
    data_hash = compute_splits_hash(paths.processed_dir)
    labels = sorted(train_df["product"].unique().tolist())

    x_train = train_df["text"].tolist()
    y_train = train_df["product"].tolist()
    x_val = val_df["text"].tolist()
    y_val = val_df["product"].tolist()

    # Define vectorizer specs
    vec_base = VectorizerSpec("word_1_2_100k_df3", (1, 2), 100000, 3)
    vec_uni = VectorizerSpec("word_1_1_100k_df3", (1, 1), 100000, 3)
    vec_tri = VectorizerSpec("word_1_3_150k_df3", (1, 3), 150000, 3)
    vec_df5 = VectorizerSpec("word_1_2_100k_df5", (1, 2), 100000, 5)
    vec_char = VectorizerSpec(
        "word_1_2_plus_char_3_4",
        (1, 2),
        80000,
        3,
        use_char_ngrams=True,
        char_ngram_range=(3, 4),
        char_max_features=30000,
        char_min_df=10,
    )

    trials: list[LogRegTrialSpec] = [
        LogRegTrialSpec("logreg_C1.0_w12_100k_df3_bal", vec_base, 1.0, "balanced"),
        LogRegTrialSpec("logreg_C2.0_w12_100k_df3_bal", vec_base, 2.0, "balanced"),
        LogRegTrialSpec("logreg_C4.0_w12_100k_df3_bal", vec_base, 4.0, "balanced"),
        LogRegTrialSpec(
            "logreg_C2.0_w12_100k_df3_none", vec_base, 2.0, None, max_iter=400, tol=5e-4
        ),
        LogRegTrialSpec("logreg_C2.0_w11_100k_df3_bal", vec_uni, 2.0, "balanced"),
        LogRegTrialSpec("logreg_C2.0_w13_150k_df3_bal", vec_tri, 2.0, "balanced"),
        LogRegTrialSpec("logreg_C2.0_w12_100k_df5_bal", vec_df5, 2.0, "balanced"),
        LogRegTrialSpec(
            "logreg_C2.0_word_char_bal", vec_char, 2.0, "balanced", max_iter=300, tol=5e-4
        ),
    ]

    # Cache transformed feature matrices per VectorizerSpec so tuning stays fast
    vec_cache: dict[str, tuple[Any, Any, Any, float]] = {}

    def get_vectorized(spec: VectorizerSpec) -> tuple[Any, Any, Any, float]:
        if spec.name not in vec_cache:
            logger.info("Fitting vectorizer '%s'...", spec.name)
            t0 = time.perf_counter()
            vec = build_tfidf_vectorizer(_cfg_for_vec(cfg, spec))
            xtr = vec.fit_transform(x_train)
            xva = vec.transform(x_val)
            vec_sec = round(time.perf_counter() - t0, 2)
            logger.info("Vectorizer '%s' -> shape=%s in %.2fs", spec.name, xtr.shape, vec_sec)
            vec_cache[spec.name] = (vec, xtr, xva, vec_sec)
        return vec_cache[spec.name]

    tuning_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []

    best_logreg_row: dict[str, Any] | None = None
    best_logreg_per_class: dict[str, float] | None = None
    tuning_csv_path = paths.reports_dir / "phase2_tuning_results.csv"

    if args.reuse_tuning_csv and tuning_csv_path.exists():
        logger.info("Reusing existing LogReg tuning results from %s", tuning_csv_path)
        existing_df = pd.read_csv(tuning_csv_path).sort_values("macro_f1", ascending=False)
        tuning_rows = existing_df.to_dict(orient="records")
        best_logreg_row = dict(tuning_rows[0])
        best_spec = next(t for t in trials if t.trial_name == best_logreg_row["trial"])
        _, xtr_b, xva_b, _ = get_vectorized(best_spec.vec_spec)
        best_clf = LogisticRegression(
            C=best_spec.c,
            max_iter=best_spec.max_iter,
            tol=best_spec.tol,
            class_weight=best_spec.class_weight,
            random_state=seed,
        )
        best_clf.fit(xtr_b, y_train)
        best_metrics = compute_classification_metrics(y_val, best_clf.predict(xva_b), labels=labels)
        best_logreg_per_class = _per_class_f1_dict(best_metrics.per_class)
    else:
        for trial in trials:
            vec, xtr, xva, vec_sec = get_vectorized(trial.vec_spec)
            t0 = time.perf_counter()
            clf = LogisticRegression(
                C=trial.c,
                max_iter=trial.max_iter,
                tol=trial.tol,
                class_weight=trial.class_weight,
                random_state=seed,
            )
            clf.fit(xtr, y_train)
            fit_sec = round(time.perf_counter() - t0, 2)
            total_sec = round(vec_sec + fit_sec, 2)

            preds = clf.predict(xva)
            metrics = compute_classification_metrics(y_val, preds, labels=labels)
            pipe = Pipeline([("tfidf", vec), ("clf", clf)])
            lat_med, lat_p95 = _measure_pipeline_latency(pipe, x_val, n_samples=200)
            cost_1k = estimate_cost_per_1k_usd(lat_med)

            with start_mlflow_run(
                experiment_name="cfpb-complaint-classifier",
                run_name=f"phase2_tune_{trial.trial_name}",
                repo_root=paths.root,
                tags={"phase": "2_tuning", "family": "logreg", "data_hash": data_hash},
            ) as (mlflow, _):
                mlflow.log_params(
                    {
                        "trial": trial.trial_name,
                        "vectorizer": trial.vec_spec.name,
                        "ngram_range": str(trial.vec_spec.ngram_range),
                        "max_features": trial.vec_spec.max_features,
                        "min_df": trial.vec_spec.min_df,
                        "use_char_ngrams": trial.vec_spec.use_char_ngrams,
                        "logreg_c": trial.c,
                        "class_weight": str(trial.class_weight),
                        "tol": trial.tol,
                    }
                )
                mlflow.log_metrics(
                    {
                        **metrics.summary_dict(),
                        "train_time_sec": total_sec,
                        "latency_median_ms": lat_med,
                        "latency_p95_ms": lat_p95,
                    }
                )

            row = {
                "trial": trial.trial_name,
                "vectorizer": trial.vec_spec.name,
                "ngram_range": str(trial.vec_spec.ngram_range),
                "use_char_ngrams": trial.vec_spec.use_char_ngrams,
                "max_features": trial.vec_spec.max_features,
                "min_df": trial.vec_spec.min_df,
                "C": trial.c,
                "class_weight": str(trial.class_weight),
                "accuracy": round(metrics.accuracy, 4),
                "macro_f1": round(metrics.macro_f1, 4),
                "weighted_f1": round(metrics.weighted_f1, 4),
                "train_time_sec": total_sec,
                "latency_median_ms": lat_med,
                "latency_p95_ms": lat_p95,
                "est_cost_per_1k_usd": cost_1k,
            }
            tuning_rows.append(row)
            pd.DataFrame(tuning_rows).sort_values("macro_f1", ascending=False).to_csv(
                tuning_csv_path, index=False
            )
            logger.info(
                "Trial %s -> acc=%.4f macro_f1=%.4f p95=%.2fms",
                trial.trial_name,
                row["accuracy"],
                row["macro_f1"],
                lat_p95,
            )

            if best_logreg_row is None or row["macro_f1"] > best_logreg_row["macro_f1"]:
                best_logreg_row = row
                best_logreg_per_class = _per_class_f1_dict(metrics.per_class)

        # Save tuning results table
        tuning_df = pd.DataFrame(tuning_rows).sort_values("macro_f1", ascending=False)
        tuning_df.to_csv(tuning_csv_path, index=False)

    # Include existing Phase 2 reference baselines (Majority & Default Baseline)
    phase2_ref = json.loads((paths.reports_dir / "phase2_summary.json").read_text(encoding="utf-8"))
    baseline_pc_df = pd.read_csv(paths.reports_dir / "baseline_val_per_class.csv")
    baseline_pc = _per_class_f1_dict(baseline_pc_df)

    for item in phase2_ref["results"]:
        if item["split_type"] != "time":
            continue
        is_dummy = "Majority" in item["model"]
        comparison_rows.append(
            {
                "model": item["model"],
                "train_rows_used": len(x_train),
                "val_rows": len(x_val),
                "accuracy": round(item["accuracy"], 4),
                "macro_f1": round(item["macro_f1"], 4),
                "weighted_f1": round(item["weighted_f1"], 4),
                "train_time_sec": item["train_time_sec"],
                "latency_median_ms": item["latency_median_ms"],
                "latency_p95_ms": item["latency_p95_ms"],
                "est_cost_per_1k_usd": 0.0
                if is_dummy
                else estimate_cost_per_1k_usd(item["latency_median_ms"]),
            }
        )
        per_class_rows.append(
            {"model": item["model"], **({c: 0.0 for c in labels} if is_dummy else baseline_pc)}
        )

    assert best_logreg_row is not None and best_logreg_per_class is not None
    comparison_rows.append(
        {
            "model": f"Tuned TF-IDF + LogReg ({best_logreg_row['trial']})",
            "train_rows_used": len(x_train),
            "val_rows": len(x_val),
            "accuracy": best_logreg_row["accuracy"],
            "macro_f1": best_logreg_row["macro_f1"],
            "weighted_f1": best_logreg_row["weighted_f1"],
            "train_time_sec": best_logreg_row["train_time_sec"],
            "latency_median_ms": best_logreg_row["latency_median_ms"],
            "latency_p95_ms": best_logreg_row["latency_p95_ms"],
            "est_cost_per_1k_usd": best_logreg_row["est_cost_per_1k_usd"],
        }
    )
    per_class_rows.append(
        {"model": f"Tuned TF-IDF + LogReg ({best_logreg_row['trial']})", **best_logreg_per_class}
    )

    # Alternative 1: TF-IDF + Calibrated LinearSVC
    vec, xtr, xva, vec_sec = get_vectorized(vec_base)
    logger.info("Training TF-IDF + Calibrated LinearSVC...")
    t0 = time.perf_counter()
    svc = CalibratedClassifierCV(
        estimator=LinearSVC(C=1.0, class_weight="balanced", random_state=seed),
        method="sigmoid",
        cv=3,
        n_jobs=3,
    )
    svc.fit(xtr, y_train)
    svc_sec = round(vec_sec + (time.perf_counter() - t0), 2)
    svc_preds = svc.predict(xva)
    svc_metrics = compute_classification_metrics(y_val, svc_preds, labels=labels)
    svc_pipe = Pipeline([("tfidf", vec), ("clf", svc)])
    svc_med, svc_p95 = _measure_pipeline_latency(svc_pipe, x_val, n_samples=200)
    with start_mlflow_run(
        experiment_name="cfpb-complaint-classifier",
        run_name="phase2_alt_calibrated_linearsvc",
        repo_root=paths.root,
        tags={"phase": "2_tuning", "family": "linearsvc", "data_hash": data_hash},
    ) as (mlflow, _):
        mlflow.log_params({"model": "CalibratedLinearSVC", "C": 1.0, "cv": 3})
        mlflow.log_metrics(
            {**svc_metrics.summary_dict(), "train_time_sec": svc_sec, "latency_p95_ms": svc_p95}
        )
    comparison_rows.append(
        {
            "model": "TF-IDF + LinearSVC (Calibrated)",
            "train_rows_used": len(x_train),
            "val_rows": len(x_val),
            "accuracy": round(svc_metrics.accuracy, 4),
            "macro_f1": round(svc_metrics.macro_f1, 4),
            "weighted_f1": round(svc_metrics.weighted_f1, 4),
            "train_time_sec": svc_sec,
            "latency_median_ms": svc_med,
            "latency_p95_ms": svc_p95,
            "est_cost_per_1k_usd": estimate_cost_per_1k_usd(svc_med),
        }
    )
    per_class_rows.append(
        {"model": "TF-IDF + LinearSVC (Calibrated)", **_per_class_f1_dict(svc_metrics.per_class)}
    )

    # Alternative 2: TF-IDF + Complement Naive Bayes
    logger.info("Training TF-IDF + ComplementNB...")
    t0 = time.perf_counter()
    cnb = ComplementNB(alpha=0.5, norm=False)
    cnb.fit(xtr, y_train)
    cnb_sec = round(vec_sec + (time.perf_counter() - t0), 2)
    cnb_preds = cnb.predict(xva)
    cnb_metrics = compute_classification_metrics(y_val, cnb_preds, labels=labels)
    cnb_pipe = Pipeline([("tfidf", vec), ("clf", cnb)])
    cnb_med, cnb_p95 = _measure_pipeline_latency(cnb_pipe, x_val, n_samples=200)
    with start_mlflow_run(
        experiment_name="cfpb-complaint-classifier",
        run_name="phase2_alt_complement_nb",
        repo_root=paths.root,
        tags={"phase": "2_tuning", "family": "complement_nb", "data_hash": data_hash},
    ) as (mlflow, _):
        mlflow.log_params({"model": "ComplementNB", "alpha": 0.5})
        mlflow.log_metrics(
            {**cnb_metrics.summary_dict(), "train_time_sec": cnb_sec, "latency_p95_ms": cnb_p95}
        )
    comparison_rows.append(
        {
            "model": "TF-IDF + ComplementNB (alpha=0.5)",
            "train_rows_used": len(x_train),
            "val_rows": len(x_val),
            "accuracy": round(cnb_metrics.accuracy, 4),
            "macro_f1": round(cnb_metrics.macro_f1, 4),
            "weighted_f1": round(cnb_metrics.weighted_f1, 4),
            "train_time_sec": cnb_sec,
            "latency_median_ms": cnb_med,
            "latency_p95_ms": cnb_p95,
            "est_cost_per_1k_usd": estimate_cost_per_1k_usd(cnb_med),
        }
    )
    per_class_rows.append(
        {"model": "TF-IDF + ComplementNB (alpha=0.5)", **_per_class_f1_dict(cnb_metrics.per_class)}
    )

    # Alternative 3: Sentence Embeddings (all-MiniLM-L6-v2) + LogisticRegression (CPU-friendly)
    minilm_name = "sentence-transformers/all-MiniLM-L6-v2"
    emb_cache_path = paths.interim_dir / f"minilm_embeddings_{args.minilm_train_rows}.npz"
    train_sub = _stratified_sample(train_df, args.minilm_train_rows, seed=seed)

    t0 = time.perf_counter()
    if emb_cache_path.exists():
        logger.info("Loading cached MiniLM embeddings from %s", emb_cache_path)
        cached = np.load(emb_cache_path)
        tr_embs = cached["tr_embs"]
        va_embs = cached["va_embs"]
        embed_sec = float(cached["embed_sec"])
    else:
        logger.info(
            "Encoding %d train + %d val texts with %s...", len(train_sub), len(val_df), minilm_name
        )
        tr_embs = encode_sentence_embeddings(
            train_sub["text"].tolist(),
            model_name=minilm_name,
            max_length=128,
            batch_size=64,
            num_threads=12,
        )
        va_embs = encode_sentence_embeddings(
            x_val, model_name=minilm_name, max_length=128, batch_size=64, num_threads=12
        )
        embed_sec = round(time.perf_counter() - t0, 2)
        np.savez_compressed(emb_cache_path, tr_embs=tr_embs, va_embs=va_embs, embed_sec=embed_sec)

    t_clf = time.perf_counter()
    emb_clf = LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=seed)
    emb_clf.fit(tr_embs, train_sub["product"].tolist())
    emb_total_sec = round(embed_sec + (time.perf_counter() - t_clf), 2)
    emb_preds = emb_clf.predict(va_embs)
    emb_metrics = compute_classification_metrics(y_val, emb_preds, labels=labels)
    emb_med, emb_p95 = _measure_minilm_latency(
        emb_clf, x_val, minilm_name, max_length=128, n_samples=40
    )

    with start_mlflow_run(
        experiment_name="cfpb-complaint-classifier",
        run_name="phase2_alt_minilm_logreg",
        repo_root=paths.root,
        tags={"phase": "2_tuning", "family": "sentence_embedding", "data_hash": data_hash},
    ) as (mlflow, _):
        mlflow.log_params(
            {"model": minilm_name, "train_rows": len(train_sub), "max_length": 128, "logreg_c": 2.0}
        )
        mlflow.log_metrics(
            {
                **emb_metrics.summary_dict(),
                "train_time_sec": emb_total_sec,
                "latency_p95_ms": emb_p95,
            }
        )

    comparison_rows.append(
        {
            "model": f"all-MiniLM-L6-v2 + LogReg ({len(train_sub):,} train)",
            "train_rows_used": len(train_sub),
            "val_rows": len(x_val),
            "accuracy": round(emb_metrics.accuracy, 4),
            "macro_f1": round(emb_metrics.macro_f1, 4),
            "weighted_f1": round(emb_metrics.weighted_f1, 4),
            "train_time_sec": emb_total_sec,
            "latency_median_ms": emb_med,
            "latency_p95_ms": emb_p95,
            "est_cost_per_1k_usd": estimate_cost_per_1k_usd(emb_med),
        }
    )
    per_class_rows.append(
        {
            "model": f"all-MiniLM-L6-v2 + LogReg ({len(train_sub):,} train)",
            **_per_class_f1_dict(emb_metrics.per_class),
        }
    )

    # Also append existing Phase 3 CPU Transformer row if available
    p3_path = paths.reports_dir / "phase3_summary.json"
    if p3_path.exists():
        p3 = json.loads(p3_path.read_text(encoding="utf-8"))
        tr_meta = p3["transformer"]
        tr_pc = _per_class_f1_dict(pd.read_csv(paths.reports_dir / "transformer_val_per_class.csv"))
        comparison_rows.append(
            {
                "model": f"Transformer ({tr_meta['model_name']}, CPU subset)",
                "train_rows_used": tr_meta["train_rows_used"],
                "val_rows": tr_meta["val_rows_evaluated"],
                "accuracy": round(tr_meta["accuracy"], 4),
                "macro_f1": round(tr_meta["macro_f1"], 4),
                "weighted_f1": round(tr_meta["weighted_f1"], 4),
                "train_time_sec": tr_meta["train_time_sec"],
                "latency_median_ms": tr_meta["latency_median_ms"],
                "latency_p95_ms": tr_meta["latency_p95_ms"],
                "est_cost_per_1k_usd": estimate_cost_per_1k_usd(tr_meta["latency_median_ms"]),
            }
        )
        per_class_rows.append(
            {"model": f"Transformer ({tr_meta['model_name']}, CPU subset)", **tr_pc}
        )

    comp_df = pd.DataFrame(comparison_rows).sort_values("macro_f1", ascending=False)
    comp_df.to_csv(paths.reports_dir / "phase2_model_comparison.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(
        paths.reports_dir / "phase2_per_class_comparison.csv", index=False
    )

    summary = {
        "data_hash": data_hash,
        "cost_assumptions": {
            "hourly_cpu_usd": HOURLY_CPU_USD,
            "assumed_hardware": "2-vCPU small CPU container (~$0.05/hr)",
            "formula": "(latency_median_ms / 1000) * 1000 / 3600 * hourly_cpu_usd",
        },
        "best_tuned_logreg": best_logreg_row,
        "comparison": comparison_rows,
    }
    (paths.reports_dir / "phase2_tuning_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info("Phase 2 tuning complete. Top model: %s", comp_df.iloc[0].to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
