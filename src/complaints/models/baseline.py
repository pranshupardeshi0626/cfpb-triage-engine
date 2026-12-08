"""Baseline classifiers: Majority Class and TF-IDF + Logistic Regression."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def build_majority_baseline() -> DummyClassifier:
    """Create a majority-class dummy baseline."""
    return DummyClassifier(strategy="most_frequent")


def build_tfidf_logreg_pipeline(cfg: dict[str, Any]) -> Pipeline:
    """Build TF-IDF (1-2 grams) + class-balanced Logistic Regression pipeline."""
    b_cfg = cfg["baseline"]
    seed = int(cfg["project"].get("random_seed", 42))
    ngram_range = tuple(b_cfg.get("tfidf_ngram_range", [1, 2]))

    vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,
        max_features=int(b_cfg.get("tfidf_max_features", 100000)),
        min_df=int(b_cfg.get("tfidf_min_df", 3)),
        sublinear_tf=bool(b_cfg.get("tfidf_sublinear_tf", True)),
        strip_accents="unicode",
    )
    clf = LogisticRegression(
        C=float(b_cfg.get("logreg_c", 2.0)),
        max_iter=int(b_cfg.get("logreg_max_iter", 1000)),
        class_weight=b_cfg.get("class_weight", "balanced"),
        random_state=seed,
    )
    return Pipeline([("tfidf", vectorizer), ("clf", clf)])


def save_sklearn_model(model: Any, output_path: Path) -> Path:
    """Persist trained scikit-learn estimator/pipeline with joblib."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    return output_path


def load_sklearn_model(model_path: Path) -> Any:
    """Load a persisted scikit-learn estimator/pipeline."""
    return joblib.load(model_path)
