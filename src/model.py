"""Model builders, persistence, and manifest creation for complaint classification."""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def build_majority_model() -> DummyClassifier:
    """Create a majority-class dummy classifier as a naive baseline."""
    return DummyClassifier(strategy="most_frequent")


def build_logreg_pipeline(config: dict) -> Pipeline:
    """Build TF-IDF (1-2 grams) + balanced Logistic Regression pipeline."""
    m_cfg = config["model"]
    vectorizer = TfidfVectorizer(
        ngram_range=tuple(m_cfg["ngram_range"]),
        max_features=m_cfg["max_features"],
        min_df=m_cfg["min_df"],
        sublinear_tf=m_cfg["sublinear_tf"],
        strip_accents="unicode",
    )
    classifier = LogisticRegression(
        C=m_cfg["logreg_c"],
        max_iter=m_cfg["logreg_max_iter"],
        class_weight=m_cfg["class_weight"],
        random_state=config["random_seed"],
    )
    return Pipeline([("tfidf", vectorizer), ("clf", classifier)])


def save_artifact(obj: Any, output_path: str | Path) -> Path:
    """Save a scikit-learn pipeline or model to disk with joblib."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    return path


def load_artifact(model_path: str | Path) -> Any:
    """Load a saved scikit-learn pipeline or model from disk."""
    return joblib.load(model_path)


def get_git_commit() -> str:
    """Return short current git commit SHA, or 'nogit' if unavailable."""
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True)
        return out.strip() or "nogit"
    except Exception:
        return "nogit"


def save_manifest(
    output_path: str | Path,
    row_counts: dict[str, int],
    val_metrics: dict[str, float],
    threshold: float,
    temperature: float,
) -> Path:
    """Write model_manifest.json with git SHA, row counts, versions, and validation metrics."""
    manifest = {
        "git_commit": get_git_commit(),
        "data_row_counts": row_counts,
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "val_metrics": val_metrics,
        "review_threshold": threshold,
        "temperature": round(temperature, 6),
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path
