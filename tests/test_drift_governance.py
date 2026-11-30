"""Tests for PSI/embedding drift detectors and SR 11-7 governance threshold gates."""

from __future__ import annotations

import numpy as np
import pandas as pd

from modelguard.config import load_governance_policy
from modelguard.monitoring.drift import (
    compute_categorical_psi,
    compute_embedding_drift,
    compute_numeric_psi,
)
from modelguard.validation.governance import evaluate_governance_gates


def test_numeric_and_categorical_psi_detect_shift() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(100, 15, size=500)
    same = rng.normal(100, 15, size=500)
    shifted = rng.normal(135, 20, size=500)

    assert compute_numeric_psi(ref, same) < 0.08
    assert compute_numeric_psi(ref, shifted) > 0.30

    ref_cat = pd.Series(["Web"] * 80 + ["Phone"] * 20)
    shifted_cat = pd.Series(["Web"] * 30 + ["Phone"] * 70)
    assert compute_categorical_psi(ref_cat, ref_cat) < 1e-4
    assert compute_categorical_psi(ref_cat, shifted_cat) > 0.50


def test_embedding_drift_detects_semantic_shift() -> None:
    rng = np.random.default_rng(9)
    ref = rng.normal(0.0, 0.2, size=(200, 32))
    ref[:, 0] += 1.0
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)

    same = rng.normal(0.0, 0.2, size=(200, 32))
    same[:, 0] += 1.0
    same /= np.linalg.norm(same, axis=1, keepdims=True)

    shifted = rng.normal(0.0, 0.2, size=(200, 32))
    shifted[:, 1] += 1.0
    shifted /= np.linalg.norm(shifted, axis=1, keepdims=True)

    d_same = compute_embedding_drift(ref, same)
    d_shift = compute_embedding_drift(ref, shifted)
    assert d_same["centroid_cosine_shift"] < 0.02
    assert d_shift["centroid_cosine_shift"] > 0.50
    assert d_shift["mmd_squared"] > d_same["mmd_squared"]


def test_governance_gate_transitions() -> None:
    policy = load_governance_policy("configs/governance_thresholds.yaml")

    all_green_metrics = {
        "out_of_time_macro_f1": 0.85,
        "baseline_lift_macro_f1": 0.02,
        "expected_calibration_error": 0.02,
        "conformal_coverage_error": 0.01,
        "max_slice_f1_gap": 0.03,
        "perturbation_flip_rate": 0.02,
        "max_feature_psi": 0.04,
        "max_embedding_drift": 0.01,
        "rolling_f1_degradation": 0.01,
    }
    res_green = evaluate_governance_gates(all_green_metrics, policy)
    assert res_green["overall_rating"] == "GREEN"
    assert res_green["decision"] == "APPROVED_FOR_PRODUCTION"

    amber_metrics = {**all_green_metrics, "max_feature_psi": 0.16}
    res_amber = evaluate_governance_gates(amber_metrics, policy)
    assert res_amber["overall_rating"] == "AMBER"
    assert res_amber["decision"] == "APPROVED_WITH_CONDITIONS"

    red_metrics = {**all_green_metrics, "expected_calibration_error": 0.12}
    res_red = evaluate_governance_gates(red_metrics, policy)
    assert res_red["overall_rating"] == "RED"
    assert res_red["decision"] == "REJECTED_REMEDIATION_REQUIRED"
