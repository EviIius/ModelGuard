"""v1 -> v2 MRM Remediation Engine: Adaptive Conformal Inference (ACI) & Rolling-Window Retraining."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from modelguard.models.calibration import TemperatureScaler, compute_reliability_curve
from modelguard.models.challengers import (
    EmbeddingLogRegModel,
    HybridLexicalSemanticModel,
    TfidfLinearSVCModel,
    get_structural_matrix,
)
from modelguard.models.conformal import SplitConformalClassifier
from modelguard.models.registry import TrainedChampionBundle


def run_adaptive_conformal_replay(
    monitor_df: pd.DataFrame,
    mon_probs: np.ndarray,
    mon_true: np.ndarray,
    cal_probs_init: np.ndarray,
    cal_true_init: np.ndarray,
    alpha: float = 0.10,
    gamma: float = 0.15,
    window_size: int = 300,
) -> dict[str, Any]:
    """
    Compare v1 Static Split Conformal vs v2 Adaptive Conformal Inference (ACI, Gibbs & Candes 2021)
    across chronological monitoring months.

    After each monthly cohort t, ACI updates:
        alpha_{t+1} = clip(alpha_t + gamma * (alpha_target - empirical_miscoverage_t), 0.005, 0.35)
    and refreshes the conformal quantile on a rolling calibration window of recent labeled feedback.
    """
    months = sorted(monitor_df["year_month"].unique().tolist())

    # Static v1 conformal fit strictly on initial calibration split
    static_cp = SplitConformalClassifier(alpha=alpha, method="lac").fit(cal_probs_init, cal_true_init)
    static_sets = static_cp.predict_sets(mon_probs)

    # Rolling buffer of LAC non-conformity scores (1 - p_true)
    rolling_scores = list((1.0 - cal_probs_init[np.arange(len(cal_true_init)), cal_true_init]).tolist())
    alpha_t = float(alpha)

    monthly_comparison: list[dict[str, Any]] = []
    static_cov_all: list[bool] = []
    aci_cov_all: list[bool] = []
    aci_set_sizes_all: list[int] = []
    static_set_sizes_all: list[int] = []

    for ym in months:
        mask = (monitor_df["year_month"] == ym).to_numpy()
        idx = np.where(mask)[0]
        if len(idx) < 15:
            continue

        sub_probs = mon_probs[idx]
        sub_true = mon_true[idx]

        # v1 Static coverage & set size
        st_sets = [static_sets[i] for i in idx]
        st_covered = [int(sub_true[j]) in st_sets[j] for j in range(len(idx))]
        st_sizes = [len(s) for s in st_sets]

        # v2 ACI quantile on rolling score window at current effective alpha_t
        win = np.array(rolling_scores[-window_size:], dtype=np.float64)
        n_w = len(win)
        q_level = min(max(float(np.ceil((n_w + 1) * (1.0 - alpha_t)) / n_w), 0.0), 1.0)
        q_t = float(np.quantile(win, q_level, method="higher"))
        threshold = 1.0 - q_t

        aci_sets: list[list[int]] = []
        for row in sub_probs:
            included = np.where(row >= threshold)[0]
            if len(included) == 0:
                included = np.array([int(np.argmax(row))])
            ordered = included[np.argsort(-row[included])].tolist()
            aci_sets.append([int(i) for i in ordered])

        aci_covered = [int(sub_true[j]) in aci_sets[j] for j in range(len(idx))]
        aci_sizes = [len(s) for s in aci_sets]
        err_t = 1.0 - float(np.mean(aci_covered))

        monthly_comparison.append(
            {
                "year_month": ym,
                "count": int(len(idx)),
                "v1_static_coverage": round(float(np.mean(st_covered)), 4),
                "v2_aci_coverage": round(float(np.mean(aci_covered)), 4),
                "v1_avg_set_size": round(float(np.mean(st_sizes)), 3),
                "v2_avg_set_size": round(float(np.mean(aci_sizes)), 3),
                "aci_alpha_t": round(alpha_t, 4),
            }
        )

        static_cov_all.extend(st_covered)
        aci_cov_all.extend(aci_covered)
        static_set_sizes_all.extend(st_sizes)
        aci_set_sizes_all.extend(aci_sizes)

        # Online ACI update + rolling feedback buffer append (simulating 30-day labeled QA feedback)
        alpha_t = float(np.clip(alpha_t + gamma * (alpha - err_t), 0.005, 0.35))
        new_scores = (1.0 - sub_probs[np.arange(len(sub_true)), sub_true]).tolist()
        rolling_scores.extend(new_scores)

    # Focus specifically on post-drift 2026 cohorts (where static coverage broke)
    post_drift = [m for m in monthly_comparison if m["year_month"] >= "2026-01"]
    v1_post_cov = float(np.mean([m["v1_static_coverage"] for m in post_drift])) if post_drift else 0.0
    v2_post_cov = float(np.mean([m["v2_aci_coverage"] for m in post_drift])) if post_drift else 0.0

    return {
        "nominal_coverage": round(1.0 - alpha, 4),
        "gamma": gamma,
        "overall_v1_static_coverage": round(float(np.mean(static_cov_all)), 4),
        "overall_v2_aci_coverage": round(float(np.mean(aci_cov_all)), 4),
        "post_drift_2026_v1_coverage": round(v1_post_cov, 4),
        "post_drift_2026_v2_coverage": round(v2_post_cov, 4),
        "v1_avg_set_size": round(float(np.mean(static_set_sizes_all)), 3),
        "v2_avg_set_size": round(float(np.mean(aci_set_sizes_all)), 3),
        "monthly_series": monthly_comparison,
    }


def run_v2_remediation_experiment(
    df: pd.DataFrame,
    emb_train: np.ndarray,
    emb_cal: np.ndarray,
    emb_test: np.ndarray,
    emb_monitor: np.ndarray,
    v1_bundle: TrainedChampionBundle,
    max_word: int = 25000,
    max_char: int = 15000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Execute a concrete SR 11-7 remediation experiment (v1 -> v2) on real CFPB data:
      1. Adaptive Conformal Inference (ACI) across all 11 monitoring months (2025-07 -> 2026-05).
      2. Out-of-cycle Rolling Retrain triggered after the Jan 2026 drift alarm:
         Retrains Hybrid Fusion on 2024-07..2026-01 (recent regime) with fresh calibration on 2026-02
         and evaluates strictly out-of-time on 2026-03..2026-05 vs v1 static model on the exact same
         2026-03..2026-05 holdout!
    """
    class_names = v1_bundle.class_names
    label_to_idx = {c: i for i, c in enumerate(class_names)}

    cal_df = df[df["split"] == "calibration"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    monitor_df = df[df["split"] == "monitor"].reset_index(drop=True)

    y_cal = cal_df["target_product"].map(label_to_idx).to_numpy(dtype=int)
    y_mon = monitor_df["target_product"].map(label_to_idx).to_numpy(dtype=int)

    cal_probs_v1 = v1_bundle.calibrator.transform(
        v1_bundle.model.predict_proba(
            cal_df["narrative_clean"].tolist(), emb_cal, get_structural_matrix(cal_df)
        )
    )
    mon_probs_v1 = v1_bundle.calibrator.transform(
        v1_bundle.model.predict_proba(
            monitor_df["narrative_clean"].tolist(), emb_monitor, get_structural_matrix(monitor_df)
        )
    )

    aci_results = run_adaptive_conformal_replay(
        monitor_df=monitor_df,
        mon_probs=mon_probs_v1,
        mon_true=y_mon,
        cal_probs_init=cal_probs_v1,
        cal_true_init=y_cal,
        alpha=v1_bundle.conformal_alpha,
        gamma=0.15,
        window_size=300,
    )

    # Rolling Post-Drift Retrain Experiment (strictly chronological):
    # Train v2 on cal + test + monitor(<=2026-01), Calibrate v2 on 2026-02, Evaluate on 2026-03..2026-05
    mon_pre_mask = (monitor_df["year_month"] <= "2026-01").to_numpy()
    mon_cal_mask = (monitor_df["year_month"] == "2026-02").to_numpy()
    mon_eval_mask = (monitor_df["year_month"] >= "2026-03").to_numpy()

    retrain_block: dict[str, Any] = {"status": "skipped"}
    if mon_pre_mask.sum() >= 100 and mon_cal_mask.sum() >= 50 and mon_eval_mask.sum() >= 100:
        v2_train_df = pd.concat(
            [cal_df, test_df, monitor_df.iloc[np.where(mon_pre_mask)[0]]], ignore_index=True
        )
        v2_emb_train = np.vstack([emb_cal, emb_test, emb_monitor[mon_pre_mask]])
        v2_y_train = v2_train_df["target_product"].map(label_to_idx).to_numpy(dtype=int)

        v2_cal_df = monitor_df.iloc[np.where(mon_cal_mask)[0]].reset_index(drop=True)
        v2_emb_cal = emb_monitor[mon_cal_mask]
        v2_y_cal = v2_cal_df["target_product"].map(label_to_idx).to_numpy(dtype=int)

        v2_eval_df = monitor_df.iloc[np.where(mon_eval_mask)[0]].reset_index(drop=True)
        v2_emb_eval = emb_monitor[mon_eval_mask]
        v2_y_eval = v2_eval_df["target_product"].map(label_to_idx).to_numpy(dtype=int)

        # Fit v2 Hybrid Fusion on the post-shift rolling window
        svc_v2 = TfidfLinearSVCModel(max_word=max_word, max_char=max_char, seed=seed).fit(
            v2_train_df["narrative_clean"].tolist(), v2_y_train
        )
        emb_lr_v2 = EmbeddingLogRegModel(seed=seed).fit(
            v2_train_df["narrative_clean"].tolist(), v2_y_train, embeddings=v2_emb_train
        )
        hybrid_v2 = HybridLexicalSemanticModel(svc_v2, emb_lr_v2)
        hybrid_v2.tune_blend_weight(v2_cal_df["narrative_clean"].tolist(), v2_emb_cal, v2_y_cal)

        raw_v2_cal = hybrid_v2.predict_proba(v2_cal_df["narrative_clean"].tolist(), v2_emb_cal)
        raw_v2_eval = hybrid_v2.predict_proba(v2_eval_df["narrative_clean"].tolist(), v2_emb_eval)
        calibrator_v2 = TemperatureScaler().fit(raw_v2_cal, v2_y_cal)
        v2_cal_probs = calibrator_v2.transform(raw_v2_cal)
        v2_eval_probs = calibrator_v2.transform(raw_v2_eval)

        cp_v2 = SplitConformalClassifier(alpha=v1_bundle.conformal_alpha, method="lac").fit(
            v2_cal_probs, v2_y_cal
        )
        v2_eval_sets = cp_v2.predict_sets(v2_eval_probs)

        # Compare v1 vs v2 on the EXACT SAME 2026-03..2026-05 post-drift holdout
        v1_eval_probs = mon_probs_v1[mon_eval_mask]
        v1_eval_sets = v1_bundle.conformal.predict_sets(v1_eval_probs)

        v1_preds = np.argmax(v1_eval_probs, axis=1)
        v2_preds = np.argmax(v2_eval_probs, axis=1)

        v1_f1 = float(f1_score(v2_y_eval, v1_preds, average="macro", zero_division=0))
        v2_f1 = float(f1_score(v2_y_eval, v2_preds, average="macro", zero_division=0))
        v1_acc = float(accuracy_score(v2_y_eval, v1_preds))
        v2_acc = float(accuracy_score(v2_y_eval, v2_preds))
        v1_ece, _ = compute_reliability_curve(v2_y_eval, v1_eval_probs)
        v2_ece, _ = compute_reliability_curve(v2_y_eval, v2_eval_probs)
        v1_cov = float(np.mean([int(v2_y_eval[i]) in v1_eval_sets[i] for i in range(len(v2_y_eval))]))
        v2_cov = float(np.mean([int(v2_y_eval[i]) in v2_eval_sets[i] for i in range(len(v2_y_eval))]))

        # Per-class F1 delta (highlighting minority class lift)
        v1_cls_f1 = f1_score(
            v2_y_eval, v1_preds, labels=list(range(len(class_names))), average=None, zero_division=0
        )
        v2_cls_f1 = f1_score(
            v2_y_eval, v2_preds, labels=list(range(len(class_names))), average=None, zero_division=0
        )
        per_class_lift = [
            {
                "product": class_names[i],
                "v1_f1": round(float(v1_cls_f1[i]), 4),
                "v2_f1": round(float(v2_cls_f1[i]), 4),
                "delta": round(float(v2_cls_f1[i] - v1_cls_f1[i]), 4),
                "support": int((v2_y_eval == i).sum()),
            }
            for i in range(len(class_names))
        ]

        retrain_block = {
            "status": "evaluated",
            "retrain_window": "2024-07 → 2026-01",
            "recalibration_window": "2026-02",
            "holdout_window": "2026-03 → 2026-05",
            "holdout_rows": int(len(v2_y_eval)),
            "v1_macro_f1": round(v1_f1, 4),
            "v2_macro_f1": round(v2_f1, 4),
            "macro_f1_lift": round(v2_f1 - v1_f1, 4),
            "v1_accuracy": round(v1_acc, 4),
            "v2_accuracy": round(v2_acc, 4),
            "accuracy_lift": round(v2_acc - v1_acc, 4),
            "v1_ece": round(v1_ece, 4),
            "v2_ece": round(v2_ece, 4),
            "v1_conformal_coverage": round(v1_cov, 4),
            "v2_conformal_coverage": round(v2_cov, 4),
            "per_class_lift": per_class_lift,
        }

    # Precompute business ROI curve on out-of-time test split for default unit economics
    test_probs_v1 = v1_bundle.calibrator.transform(
        v1_bundle.model.predict_proba(
            test_df["narrative_clean"].tolist(), emb_test, get_structural_matrix(test_df)
        )
    )
    y_test = test_df["target_product"].map(label_to_idx).to_numpy(dtype=int)
    top_confs = np.max(test_probs_v1, axis=1)
    correct = (np.argmax(test_probs_v1, axis=1) == y_test).astype(float)

    roi_thresholds: list[dict[str, Any]] = []
    for tau in np.round(np.linspace(0.35, 0.95, 13), 2):
        auto_mask = top_confs >= tau
        auto_rate = float(auto_mask.mean())
        abstain_rate = 1.0 - auto_rate
        error_on_auto = float((1.0 - correct[auto_mask]).mean()) if auto_mask.any() else 0.0
        # Default unit economics: $45 per misroute, $8 per human review, 100k annual volume
        cost_per_doc = auto_rate * error_on_auto * 45.0 + abstain_rate * 8.0
        roi_thresholds.append(
            {
                "threshold": float(tau),
                "auto_route_rate": round(auto_rate, 4),
                "abstention_rate": round(abstain_rate, 4),
                "auto_error_rate": round(error_on_auto, 4),
                "default_cost_per_doc": round(cost_per_doc, 3),
            }
        )

    return {
        "aci": aci_results,
        "rolling_retrain": retrain_block,
        "roi_curve": roi_thresholds,
    }
