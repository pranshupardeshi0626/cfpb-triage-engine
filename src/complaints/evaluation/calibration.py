"""Probability calibration (Temperature Scaling) and reliability curve diagnostics."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / exp_vals.sum(axis=1, keepdims=True)


@dataclass
class CalibrationStats:
    """Binned reliability statistics and Expected Calibration Error (ECE)."""

    ece: float
    nll: float
    brier: float
    bin_confidences: list[float]
    bin_accuracies: list[float]
    bin_counts: list[int]


def compute_calibration_stats(
    y_true_idx: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> CalibrationStats:
    """Compute ECE, negative log-likelihood, multiclass Brier score, and reliability bins."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == y_true_idx).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_confs: list[float] = []
    bin_accs: list[float] = []
    bin_counts: list[int] = []

    ece = 0.0
    n = len(y_true_idx)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        cnt = int(mask.sum())
        bin_counts.append(cnt)
        if cnt == 0:
            bin_confs.append(float((lo + hi) / 2.0))
            bin_accs.append(0.0)
            continue
        avg_conf = float(confidences[mask].mean())
        avg_acc = float(correct[mask].mean())
        bin_confs.append(avg_conf)
        bin_accs.append(avg_acc)
        ece += (cnt / n) * abs(avg_acc - avg_conf)

    nll = float(log_loss(y_true_idx, probs, labels=list(range(probs.shape[1]))))
    one_hot = np.eye(probs.shape[1])[y_true_idx]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    return CalibrationStats(
        ece=round(ece, 6),
        nll=round(nll, 6),
        brier=round(brier, 6),
        bin_confidences=bin_confs,
        bin_accuracies=bin_accs,
        bin_counts=bin_counts,
    )


class TemperatureScaler:
    """Single-parameter temperature scaling (logits / T) preserving argmax accuracy."""

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = float(temperature)

    def fit(self, logits: np.ndarray, y_true_idx: np.ndarray) -> TemperatureScaler:
        """Fit T > 0 minimizing NLL on validation logits."""

        def _nll(temp: float) -> float:
            probs = softmax(logits / temp)
            return float(log_loss(y_true_idx, probs, labels=list(range(logits.shape[1]))))

        res = minimize_scalar(_nll, bounds=(0.1, 10.0), method="bounded")
        self.temperature = float(res.x)
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        """Return temperature-scaled probability matrix."""
        return softmax(logits / self.temperature)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"temperature": self.temperature}, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> TemperatureScaler:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(temperature=float(data["temperature"]))


def plot_reliability_diagram(
    uncal: CalibrationStats,
    cal: CalibrationStats,
    temperature: float,
    output_path: Path,
) -> Path:
    """Save side-by-side / overlaid before-vs-after reliability diagram."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 6))

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")

    u_mask = np.asarray(uncal.bin_counts) > 0
    c_mask = np.asarray(cal.bin_counts) > 0

    ax.plot(
        np.asarray(uncal.bin_confidences)[u_mask],
        np.asarray(uncal.bin_accuracies)[u_mask],
        marker="o",
        linewidth=2,
        label=f"Uncalibrated (ECE={uncal.ece:.4f})",
    )
    ax.plot(
        np.asarray(cal.bin_confidences)[c_mask],
        np.asarray(cal.bin_accuracies)[c_mask],
        marker="s",
        linewidth=2,
        label=f"Temperature Scaled T={temperature:.2f} (ECE={cal.ece:.4f})",
    )

    ax.set_xlabel("Mean Predicted Confidence", fontsize=11)
    ax.set_ylabel("Empirical Accuracy", fontsize=11)
    ax.set_title("Reliability Diagram (Validation: June 2026)", fontsize=13)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path
