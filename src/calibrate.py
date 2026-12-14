"""Temperature scaling probability calibration and calibration diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold


def softmax(logits: np.ndarray) -> np.ndarray:
    """Convert raw logit scores into normalized row-wise probabilities."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum(axis=1, keepdims=True)


def compute_calibration_stats(
    y_true_idx: np.ndarray, probs: np.ndarray, num_bins: int = 10
) -> dict:
    """Compute ECE, NLL, Brier score, and reliability bin arrays."""
    confidences = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y_true_idx).astype(float)
    edges = np.linspace(0.0, 1.0, num_bins + 1)

    ece, bin_confs, bin_accs, bin_counts = 0.0, [], [], []
    for i in range(num_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (
            (confidences >= lo) & (confidences <= hi)
            if i == 0
            else (confidences > lo) & (confidences <= hi)
        )
        cnt = int(mask.sum())
        bin_counts.append(cnt)
        if cnt > 0:
            avg_c, avg_a = float(confidences[mask].mean()), float(correct[mask].mean())
            ece += (cnt / len(y_true_idx)) * abs(avg_a - avg_c)
            bin_confs.append(avg_c)
            bin_accs.append(avg_a)
        else:
            bin_confs.append(float((lo + hi) / 2.0))
            bin_accs.append(0.0)

    nll = float(log_loss(y_true_idx, probs, labels=list(range(probs.shape[1]))))
    one_hot = np.eye(probs.shape[1])[y_true_idx]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    return {
        "ece": round(ece, 6),
        "nll": round(nll, 6),
        "brier": round(brier, 6),
        "bin_confidences": bin_confs,
        "bin_accuracies": bin_accs,
        "bin_counts": bin_counts,
    }


def _temperature_nll(temperature: float, logits: np.ndarray, y_true_idx: np.ndarray) -> float:
    scaled_probs = softmax(logits / temperature)
    return float(log_loss(y_true_idx, scaled_probs, labels=list(range(logits.shape[1]))))


def fit_temperature(logits: np.ndarray, y_true_idx: np.ndarray) -> float:
    """Find scalar temperature T minimizing negative log-likelihood on logits."""
    res = minimize_scalar(
        _temperature_nll, args=(logits, y_true_idx), bounds=(0.1, 10.0), method="bounded"
    )
    return float(res.x)


def cross_fit_temperature(
    logits: np.ndarray, y_true_idx: np.ndarray, seed: int = 42
) -> tuple[np.ndarray, float]:
    """Run 5-fold OOF temperature scaling for unbiased validation probs, then fit final T."""
    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_probs = np.zeros_like(softmax(logits))
    for train_idx, holdout_idx in kfold.split(logits, y_true_idx):
        fold_temp = fit_temperature(logits[train_idx], y_true_idx[train_idx])
        oof_probs[holdout_idx] = softmax(logits[holdout_idx] / fold_temp)
    final_temp = fit_temperature(logits, y_true_idx)
    return oof_probs, final_temp


def save_temperature(temperature: float, output_path: str | Path) -> Path:
    """Save fitted temperature scalar to JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"temperature": float(temperature)}, indent=2), encoding="utf-8")
    return path


def load_temperature(path: str | Path) -> float:
    """Load saved temperature scalar from JSON."""
    return float(json.loads(Path(path).read_text(encoding="utf-8"))["temperature"])
