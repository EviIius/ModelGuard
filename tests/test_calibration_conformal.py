"""Tests for Temperature Scaling calibration and Split Conformal Prediction guarantees."""

from __future__ import annotations

import numpy as np
from scipy.special import softmax

from modelguard.models.calibration import (
    TemperatureScaler,
    compute_nll,
    compute_reliability_curve,
)
from modelguard.models.conformal import (
    SplitConformalClassifier,
    evaluate_conformal_sets,
    make_routing_decision,
)


def test_temperature_scaling_reduces_overconfident_nll() -> None:
    rng = np.random.default_rng(7)
    n, k = 600, 4
    true_logits = rng.normal(0, 1.4, size=(n, k))
    true_probs = softmax(true_logits, axis=1)
    y = np.array([rng.choice(k, p=p) for p in true_probs])

    # Simulate an overconfident classifier (logits multiplied by 3.5)
    overconf_probs = softmax(true_logits * 3.5, axis=1)
    cal_probs, test_probs = overconf_probs[:300], overconf_probs[300:]
    y_cal, y_test = y[:300], y[300:]

    nll_before = compute_nll(y_test, test_probs)
    ece_before, _ = compute_reliability_curve(y_test, test_probs)

    scaler = TemperatureScaler().fit(cal_probs, y_cal)
    scaled_test = scaler.transform(test_probs)
    nll_after = compute_nll(y_test, scaled_test)
    ece_after, _ = compute_reliability_curve(y_test, scaled_test)

    assert scaler.temperature > 1.5
    assert nll_after < nll_before
    assert ece_after < ece_before


def test_split_conformal_achieves_nominal_coverage_under_exchangeability() -> None:
    rng = np.random.default_rng(123)
    n, k = 1200, 4
    logits = rng.normal(0, 1.5, size=(n, k))
    probs = softmax(logits, axis=1)
    y = np.array([rng.choice(k, p=p) for p in probs])

    cal_p, test_p = probs[:500], probs[500:]
    y_cal, y_test = y[:500], y[500:]

    cp_lac = SplitConformalClassifier(alpha=0.10, method="lac").fit(cal_p, y_cal)
    sets_lac = cp_lac.predict_sets(test_p)
    metrics_lac = evaluate_conformal_sets(y_test, test_p, sets_lac, confidence_floor=0.55)
    assert 0.86 <= metrics_lac["empirical_coverage"] <= 0.94
    assert metrics_lac["avg_set_size"] >= 1.0

    # Non-randomized APS guarantees >= 1 - alpha marginal coverage (conservatively over-covers on discrete 4-class probs)
    cp_aps = SplitConformalClassifier(alpha=0.10, method="aps").fit(cal_p, y_cal)
    sets_aps = cp_aps.predict_sets(test_p)
    metrics_aps = evaluate_conformal_sets(y_test, test_p, sets_aps, confidence_floor=0.55)
    assert metrics_aps["empirical_coverage"] >= 0.88
    assert metrics_aps["avg_set_size"] >= 1.0


def test_routing_policy_abstains_on_ambiguous_or_ood() -> None:
    # Clear in-distribution singleton
    decision, _ = make_routing_decision(
        probs_row=np.array([0.91, 0.05, 0.02, 0.02]),
        pred_set=[0],
        ood_distance=0.18,
        ood_threshold=0.45,
        confidence_floor=0.55,
    )
    assert decision == "AUTO_ROUTE"

    # Ambiguous conformal set
    decision2, reasons2 = make_routing_decision(
        probs_row=np.array([0.60, 0.35, 0.03, 0.02]),
        pred_set=[0, 1],
        ood_distance=0.20,
        ood_threshold=0.45,
        confidence_floor=0.55,
    )
    assert decision2 == "ABSTAIN_HUMAN_REVIEW"
    assert any("Conformal" in r for r in reasons2)

    # OOD narrative
    decision3, reasons3 = make_routing_decision(
        probs_row=np.array([0.85, 0.08, 0.04, 0.03]),
        pred_set=[0],
        ood_distance=0.72,
        ood_threshold=0.45,
        confidence_floor=0.55,
    )
    assert decision3 == "ABSTAIN_HUMAN_REVIEW"
    assert any("OOD" in r for r in reasons3)
