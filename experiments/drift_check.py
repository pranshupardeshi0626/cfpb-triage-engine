"""Optional PSI check comparing predicted-product mix between validation and test."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_config
from src.model import load_artifact


def compute_psi(expected_shares: np.ndarray, actual_shares: np.ndarray) -> float:
    """Calculate Population Stability Index across aligned class probability shares."""
    eps = 1e-6
    exp = np.clip(expected_shares, eps, 1.0)
    act = np.clip(actual_shares, eps, 1.0)
    return float(np.sum((act - exp) * np.log(act / exp)))


def main() -> None:
    """Compare June (val) vs July (test) predicted class shares without using test labels."""
    config = load_config("configs/config.yaml")
    processed_dir = Path(config["paths"]["processed_dir"])
    val_df = pd.read_parquet(processed_dir / "val.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")
    model = load_artifact(Path(config["paths"]["models_dir"]) / "baseline_tfidf_logreg.joblib")

    classes = list(model.classes_)
    val_counts = (
        pd.Series(model.predict(val_df["text"])).value_counts().reindex(classes, fill_value=0)
    )
    test_counts = (
        pd.Series(model.predict(test_df["text"])).value_counts().reindex(classes, fill_value=0)
    )
    psi = compute_psi(
        (val_counts / len(val_df)).to_numpy(), (test_counts / len(test_df)).to_numpy()
    )
    status = "stable" if psi < 0.10 else ("moderate_shift" if psi < 0.25 else "major_shift")
    print(json.dumps({"val_vs_test_pred_psi": round(psi, 4), "status": status}, indent=2))


if __name__ == "__main__":
    main()
