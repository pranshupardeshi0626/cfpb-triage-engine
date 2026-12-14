"""Linear model explainability: global top n-grams per class and local prediction attribution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _get_vectorizer_and_clf(pipeline: Any) -> tuple[Any, Any]:
    """Extract (vectorizer, classifier) from a scikit-learn Pipeline."""
    if hasattr(pipeline, "named_steps"):
        steps = list(pipeline.named_steps.values())
        return steps[0], steps[-1]
    raise ValueError("Expected a scikit-learn Pipeline with named_steps.")


def extract_top_ngrams_per_class(pipeline: Any, top_n: int = 12) -> pd.DataFrame:
    """Return top positive weighted n-grams per product class from a linear TF-IDF classifier."""
    vec, clf = _get_vectorizer_and_clf(pipeline)
    feature_names = vec.get_feature_names_out()
    classes = list(clf.classes_)
    coef = np.asarray(clf.coef_)

    rows: list[dict[str, Any]] = []
    for class_idx, product in enumerate(classes):
        weights = coef[class_idx]
        top_indices = np.argsort(weights)[::-1][:top_n]
        for rank, feat_idx in enumerate(top_indices, start=1):
            rows.append(
                {
                    "product": product,
                    "rank": rank,
                    "term": str(feature_names[int(feat_idx)]),
                    "weight": round(float(weights[int(feat_idx)]), 4),
                }
            )
    return pd.DataFrame(rows)


def explain_prediction(
    pipeline: Any,
    cleaned_text: str,
    predicted_class: str,
    top_n: int = 5,
) -> list[dict[str, float | str]]:
    """Return top contributing present n-grams (tfidf_val * class_weight) for one prediction."""
    vec, clf = _get_vectorizer_and_clf(pipeline)
    classes = list(clf.classes_)
    if predicted_class not in classes:
        return []
    class_idx = classes.index(predicted_class)
    weights = np.asarray(clf.coef_[class_idx])
    feature_names = vec.get_feature_names_out()

    x_vec = vec.transform([cleaned_text])
    _, col_indices = x_vec.nonzero()
    if len(col_indices) == 0:
        return []

    data = x_vec.data
    contribs = data * weights[col_indices]
    # Keep positive contributions first (if all <= 0, fall back to largest signed values)
    pos_mask = contribs > 0
    if np.any(pos_mask):
        cand_cols = col_indices[pos_mask]
        cand_vals = contribs[pos_mask]
    else:
        cand_cols = col_indices
        cand_vals = contribs

    order = np.argsort(cand_vals)[::-1][:top_n]
    return [
        {
            "term": str(feature_names[int(cand_cols[i])]),
            "contribution": round(float(cand_vals[i]), 4),
        }
        for i in order
    ]


def plot_top_ngrams_per_class(
    ngrams_df: pd.DataFrame,
    output_path: Path,
    top_n: int = 8,
) -> Path:
    """Save a multi-panel horizontal bar chart of top weighted n-grams for each class."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    products = list(dict.fromkeys(ngrams_df["product"].tolist()))
    n_cols = 3
    n_rows = int(np.ceil(len(products) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3.3 * n_rows))
    axes_flat = np.asarray(axes).reshape(-1)

    for idx, prod in enumerate(products):
        ax = axes_flat[idx]
        sub = ngrams_df[ngrams_df["product"] == prod].head(top_n).iloc[::-1]
        ax.barh(sub["term"], sub["weight"], color="#2b6cb0")
        short_title = prod if len(prod) <= 34 else prod[:31] + "..."
        ax.set_title(short_title, fontsize=10, fontweight="bold")
        ax.tick_params(axis="both", labelsize=8)
        ax.grid(axis="x", alpha=0.25)

    for j in range(len(products), len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle("Top Weighted TF-IDF N-Grams per CFPB Product Class", fontsize=14, y=0.995)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path
