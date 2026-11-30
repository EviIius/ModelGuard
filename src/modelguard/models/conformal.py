"""Split Conformal Prediction (LAC/APS) and MRM human-review abstention routing policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np


@dataclass
class SplitConformalClassifier:
    """Finite-sample coverage-guaranteed Split Conformal Prediction for multi-class NLP."""

    alpha: float = 0.10
    method: Literal["lac", "aps"] = "lac"
    q_hat: float = 0.90
    calibration_size: int = 0

    def _lac_scores(self, probs: np.ndarray, y: np.ndarray) -> np.ndarray:
        return 1.0 - probs[np.arange(len(y)), y]

    def _aps_scores(self, probs: np.ndarray, y: np.ndarray) -> np.ndarray:
        order = np.argsort(-probs, axis=1)
        sorted_probs = np.take_along_axis(probs, order, axis=1)
        cumsum = np.cumsum(sorted_probs, axis=1)
        scores = np.zeros(len(y), dtype=np.float64)
        for i in range(len(y)):
            rank = int(np.where(order[i] == y[i])[0][0])
            scores[i] = float(cumsum[i, rank])
        return scores

    def fit(self, probs_cal: np.ndarray, y_cal: np.ndarray) -> SplitConformalClassifier:
        n = len(y_cal)
        if n < 5:
            raise ValueError("Need at least 5 calibration samples for split conformal prediction.")
        scores = self._lac_scores(probs_cal, y_cal) if self.method == "lac" else self._aps_scores(probs_cal, y_cal)
        q_level = min(float(np.ceil((n + 1) * (1.0 - self.alpha)) / n), 1.0)
        self.q_hat = float(np.quantile(scores, q_level, method="higher"))
        self.calibration_size = int(n)
        return self

    def predict_sets(self, probs: np.ndarray) -> list[list[int]]:
        """Return conformal prediction set (indices sorted by descending probability) per sample."""
        sets: list[list[int]] = []
        if self.method == "lac":
            threshold = 1.0 - self.q_hat
            for row in probs:
                included = np.where(row >= threshold)[0]
                if len(included) == 0:
                    included = np.array([int(np.argmax(row))])
                ordered = included[np.argsort(-row[included])].tolist()
                sets.append([int(i) for i in ordered])
        else:
            for row in probs:
                order = np.argsort(-row)
                cumsum = np.cumsum(row[order])
                k = int(np.searchsorted(cumsum, self.q_hat, side="left")) + 1
                k = max(1, min(k, len(row)))
                sets.append([int(i) for i in order[:k]])
        return sets


def evaluate_conformal_sets(
    y_true: np.ndarray,
    probs: np.ndarray,
    pred_sets: list[list[int]],
    confidence_floor: float = 0.55,
) -> dict[str, Any]:
    """Compute conformal coverage, set size, abstention rate, and selective accuracy metrics."""
    n = len(y_true)
    covered = np.array([int(y_true[i]) in pred_sets[i] for i in range(n)], dtype=bool)
    set_sizes = np.array([len(s) for s in pred_sets], dtype=int)
    top_preds = np.argmax(probs, axis=1)
    top_confs = np.max(probs, axis=1)
    correct = top_preds == y_true

    auto_routed = (set_sizes == 1) & (top_confs >= confidence_floor)
    abstained = ~auto_routed

    auto_acc = float(correct[auto_routed].mean()) if auto_routed.any() else None
    abstain_acc = float(correct[abstained].mean()) if abstained.any() else None

    # Selective accuracy vs coverage curve across abstention percentiles
    curve: list[dict[str, Any]] = []
    sorted_idx = np.argsort(-top_confs)
    for cov_pct in (100, 95, 90, 85, 80, 75, 70, 60, 50):
        k = max(1, int(round(n * (cov_pct / 100.0))))
        sel = sorted_idx[:k]
        curve.append(
            {
                "coverage_pct": cov_pct,
                "abstention_pct": 100 - cov_pct,
                "selective_accuracy": round(float(correct[sel].mean()), 4),
                "min_confidence": round(float(top_confs[sel[-1]]), 4),
            }
        )

    return {
        "empirical_coverage": round(float(covered.mean()), 4),
        "avg_set_size": round(float(set_sizes.mean()), 4),
        "singleton_rate": round(float((set_sizes == 1).mean()), 4),
        "auto_route_rate": round(float(auto_routed.mean()), 4),
        "abstention_rate": round(float(abstained.mean()), 4),
        "overall_accuracy": round(float(correct.mean()), 4),
        "auto_routed_accuracy": round(auto_acc, 4) if auto_acc is not None else None,
        "abstained_top1_accuracy": round(abstain_acc, 4) if abstain_acc is not None else None,
        "selective_accuracy_curve": curve,
    }


def make_routing_decision(
    probs_row: np.ndarray,
    pred_set: list[int],
    ood_distance: float,
    ood_threshold: float,
    confidence_floor: float = 0.55,
) -> tuple[Literal["AUTO_ROUTE", "ABSTAIN_HUMAN_REVIEW"], list[str]]:
    """Apply MRM triage control policy combining conformal ambiguity, confidence floor, and OOD distance."""
    reasons: list[str] = []
    top_conf = float(np.max(probs_row))

    if len(pred_set) > 1:
        reasons.append(f"Conformal prediction set contains {len(pred_set)} plausible products")
    if top_conf < confidence_floor:
        reasons.append(f"Calibrated confidence ({top_conf:.2f}) below floor ({confidence_floor:.2f})")
    if ood_distance > ood_threshold:
        reasons.append(
            f"Semantic OOD distance ({ood_distance:.3f}) exceeds 99th-pct threshold ({ood_threshold:.3f})"
        )

    if reasons:
        return "ABSTAIN_HUMAN_REVIEW", reasons
    return "AUTO_ROUTE", ["Singleton conformal set, calibrated confidence above floor, and in-distribution"]
