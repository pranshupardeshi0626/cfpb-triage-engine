"""Probability calibration (Temperature Scaling) and reliability curve diagnostics."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.isotonic import IsotonicRegression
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


class VectorScaler:
    """Per-class affine logit calibration: softmax(w_k * logit_k + b_k)."""

    def __init__(self, weights: np.ndarray | None = None, biases: np.ndarray | None = None) -> None:
        self.weights = weights
        self.biases = biases

    def fit(self, logits: np.ndarray, y_true_idx: np.ndarray, reg: float = 1e-4) -> VectorScaler:
        """Fit per-class scale and bias parameters by minimizing NLL."""
        n_classes = logits.shape[1]
        x0 = np.concatenate([np.ones(n_classes), np.zeros(n_classes)])

        def _obj(params: np.ndarray) -> float:
            w = params[:n_classes]
            b = params[n_classes:]
            probs = softmax(logits * w + b)
            nll = float(log_loss(y_true_idx, probs, labels=list(range(n_classes))))
            penalty = reg * float(np.sum((w - 1.0) ** 2) + np.sum(b**2))
            return nll + penalty

        res = minimize(_obj, x0, method="L-BFGS-B")
        self.weights = res.x[:n_classes].astype(float)
        self.biases = res.x[n_classes:].astype(float)
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        """Return vector-scaled probability matrix."""
        assert self.weights is not None and self.biases is not None
        return softmax(logits * self.weights + self.biases)


class IsotonicCalibrator:
    """One-vs-rest non-parametric isotonic regression calibration with row normalization."""

    def __init__(self) -> None:
        self.calibrators: list[IsotonicRegression] = []

    def fit(self, probs: np.ndarray, y_true_idx: np.ndarray) -> IsotonicCalibrator:
        """Fit one IsotonicRegression per class on uncalibrated probabilities."""
        n_classes = probs.shape[1]
        self.calibrators = []
        for k in range(n_classes):
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            y_bin = (y_true_idx == k).astype(float)
            iso.fit(probs[:, k], y_bin)
            self.calibrators.append(iso)
        return self

    def predict_proba(self, probs: np.ndarray) -> np.ndarray:
        """Return normalized isotonic-calibrated probability matrix."""
        cal_cols = [iso.predict(probs[:, k]) for k, iso in enumerate(self.calibrators)]
        mat = np.column_stack(cal_cols)
        row_sums = mat.sum(axis=1, keepdims=True)
        # Fall back to uniform only if every class calibrator outputs 0
        safe_sums = np.where(row_sums > 0, row_sums, 1.0)
        out = mat / safe_sums
        zero_rows = row_sums[:, 0] == 0
        if np.any(zero_rows):
            out[zero_rows] = 1.0 / probs.shape[1]
        return out


def bootstrap_ece_ci(
    y_true_idx: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute ECE point estimate and 95% percentile bootstrap CI."""
    point = compute_calibration_stats(y_true_idx, probs, n_bins=n_bins).ece
    confidences = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y_true_idx).astype(float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(confidences, bin_edges[1:-1], right=True), 0, n_bins - 1)

    rng = np.random.default_rng(seed)
    n = len(y_true_idx)
    eces = np.empty(n_resamples, dtype=float)
    for r in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        b_id = bin_ids[idx]
        c_val = confidences[idx]
        corr_val = correct[idx]
        sum_conf = np.bincount(b_id, weights=c_val, minlength=n_bins)
        sum_acc = np.bincount(b_id, weights=corr_val, minlength=n_bins)
        eces[r] = float(np.sum(np.abs(sum_acc - sum_conf)) / n)
    return (
        round(float(point), 4),
        round(float(np.percentile(eces, 2.5)), 4),
        round(float(np.percentile(eces, 97.5)), 4),
    )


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


def plot_calibration_comparison(
    curves: list[tuple[str, CalibrationStats]],
    output_path: Path,
    title: str = "Calibration Comparison (5-Fold OOF Validation)",
) -> Path:
    """Plot multiple reliability curves against the ideal diagonal."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")

    markers = ["o", "s", "^", "D"]
    for i, (label, stats) in enumerate(curves):
        mask = np.asarray(stats.bin_counts) > 0
        ax.plot(
            np.asarray(stats.bin_confidences)[mask],
            np.asarray(stats.bin_accuracies)[mask],
            marker=markers[i % len(markers)],
            linewidth=2,
            label=f"{label} (ECE={stats.ece:.4f})",
        )

    ax.set_xlabel("Mean Predicted Confidence", fontsize=11)
    ax.set_ylabel("Empirical Accuracy", fontsize=11)
    ax.set_title(title, fontsize=13)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path
