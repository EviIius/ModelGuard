"""Post-hoc multi-class probability calibration (Temperature Scaling) and calibration diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

EPS = 1e-12


def probs_to_logits(probs: np.ndarray) -> np.ndarray:
    """Convert a probability matrix to centered log-probabilities."""
    clipped = np.clip(probs, EPS, 1.0)
    clipped = clipped / clipped.sum(axis=1, keepdims=True)
    return np.log(clipped)


def compute_multiclass_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Multi-class Brier score (mean squared error across one-hot targets)."""
    n_samples, n_classes = probs.shape
    one_hot = np.zeros((n_samples, n_classes), dtype=np.float64)
    one_hot[np.arange(n_samples), y_true] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_nll(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Negative log-likelihood (cross-entropy)."""
    clipped = np.clip(probs, EPS, 1.0)
    return float(-np.mean(np.log(clipped[np.arange(len(y_true)), y_true])))


def compute_reliability_curve(
    y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10
) -> tuple[float, list[dict[str, Any]]]:
    """Compute top-label Expected Calibration Error (ECE) and reliability curve bins."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[dict[str, Any]] = []
    n = len(y_true)

    for i in range(n_bins):
        low, high = float(bin_edges[i]), float(bin_edges[i + 1])
        mask = (confidences >= low) & (confidences <= high) if i == 0 else (confidences > low) & (confidences <= high)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(confidences[mask].mean())
            avg_acc = float(accuracies[mask].mean())
            gap = abs(avg_acc - avg_conf)
            ece += (count / max(n, 1)) * gap
            bins.append(
                {
                    "bin_low": round(low, 2),
                    "bin_high": round(high, 2),
                    "count": count,
                    "mean_confidence": round(avg_conf, 4),
                    "empirical_accuracy": round(avg_acc, 4),
                    "gap": round(gap, 4),
                }
            )
        else:
            bins.append(
                {
                    "bin_low": round(low, 2),
                    "bin_high": round(high, 2),
                    "count": 0,
                    "mean_confidence": None,
                    "empirical_accuracy": None,
                    "gap": None,
                }
            )
    return float(ece), bins


@dataclass
class TemperatureScaler:
    """Single-parameter temperature scaling fit strictly on a held-out temporal calibration split."""

    temperature: float = 1.0

    def fit(self, probs_cal: np.ndarray, y_cal: np.ndarray) -> TemperatureScaler:
        logits = probs_to_logits(probs_cal)

        def nll_loss(log_temp: np.ndarray) -> float:
            temp = float(np.exp(log_temp[0]))
            scaled = log_softmax(logits / temp, axis=1)
            return float(-np.mean(scaled[np.arange(len(y_cal)), y_cal]))

        res = minimize(
            nll_loss,
            x0=np.array([0.0]),
            method="L-BFGS-B",
            bounds=[(-2.5, 2.5)],
        )
        self.temperature = float(np.exp(res.x[0]))
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        logits = probs_to_logits(probs)
        return softmax(logits / self.temperature, axis=1)
