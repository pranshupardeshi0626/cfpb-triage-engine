"""Export validation misclassifications for structured qualitative error analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def export_validation_mistakes(
    val_df: pd.DataFrame,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    output_path: Path,
    n_samples: int = 50,
    seed: int = 42,
) -> pd.DataFrame:
    """Sample n_samples validation misclassifications deterministically and export to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    work = val_df.copy().reset_index(drop=True)
    work["pred_product"] = y_pred
    work["confidence"] = np.round(confidences, 4)

    mistakes = work[work["product"] != work["pred_product"]].copy()
    sample = mistakes.sample(n=min(n_samples, len(mistakes)), random_state=seed).reset_index(
        drop=True
    )
    sample["text_snippet"] = sample["text"].str.slice(0, 400)
    sample["has_redaction"] = sample["text"].str.contains("<REDACTED>|<DATE>", regex=True)

    cols = [
        "complaint_id",
        "date_received",
        "product",
        "pred_product",
        "confidence",
        "issue",
        "has_redaction",
        "text_snippet",
    ]
    export_df = sample[cols]
    export_df.to_csv(output_path, index=False)
    return export_df
