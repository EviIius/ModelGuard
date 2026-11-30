"""Monthly temporal drift monitor: PSI, semantic embedding centroid/MMD shift, JS divergence, rolling F1."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, jensenshannon
from sklearn.metrics import f1_score

from modelguard.models.challengers import get_structural_matrix
from modelguard.models.registry import TrainedChampionBundle

EPS = 1e-6


def compute_numeric_psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index for continuous features using reference quantile bin edges."""
    if len(ref) < 5 or len(cur) < 5:
        return 0.0
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_hist, _ = np.histogram(ref, bins=edges)
    cur_hist, _ = np.histogram(cur, bins=edges)
    ref_pct = np.clip(ref_hist / max(len(ref), 1), EPS, 1.0)
    cur_pct = np.clip(cur_hist / max(len(cur), 1), EPS, 1.0)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compute_categorical_psi(ref: pd.Series, cur: pd.Series) -> float:
    """Population Stability Index for categorical features."""
    categories = sorted(set(ref.astype(str).unique()) | set(cur.astype(str).unique()))
    ref_counts = ref.astype(str).value_counts(normalize=True)
    cur_counts = cur.astype(str).value_counts(normalize=True)
    psi = 0.0
    for cat in categories:
        r = max(float(ref_counts.get(cat, 0.0)), EPS)
        c = max(float(cur_counts.get(cat, 0.0)), EPS)
        psi += (c - r) * np.log(c / r)
    return float(psi)


def compute_embedding_drift(
    ref_emb: np.ndarray,
    cur_emb: np.ndarray,
    max_mmd_samples: int = 250,
    seed: int = 42,
) -> dict[str, float]:
    """Compute cosine centroid shift and RBF-kernel Maximum Mean Discrepancy (MMD^2)."""
    ref_mean = ref_emb.mean(axis=0)
    cur_mean = cur_emb.mean(axis=0)
    ref_norm = float(np.linalg.norm(ref_mean))
    cur_norm = float(np.linalg.norm(cur_mean))
    cos_sim = float(np.dot(ref_mean, cur_mean) / max(ref_norm * cur_norm, EPS))
    centroid_shift = float(max(0.0, 1.0 - cos_sim))

    rng = np.random.default_rng(seed)
    n_ref = min(len(ref_emb), max_mmd_samples)
    n_cur = min(len(cur_emb), max_mmd_samples)
    x = ref_emb[rng.choice(len(ref_emb), size=n_ref, replace=False)]
    y = cur_emb[rng.choice(len(cur_emb), size=n_cur, replace=False)]

    # Median heuristic bandwidth
    xy_dist_sq = cdist(x, y, metric="sqeuclidean")
    sigma_sq = float(np.median(xy_dist_sq))
    gamma = 1.0 / max(2.0 * sigma_sq, EPS)

    k_xx = np.exp(-gamma * cdist(x, x, metric="sqeuclidean"))
    k_yy = np.exp(-gamma * cdist(y, y, metric="sqeuclidean"))
    k_xy = np.exp(-gamma * xy_dist_sq)
    mmd_sq = float(max(0.0, k_xx.mean() + k_yy.mean() - 2.0 * k_xy.mean()))

    return {
        "centroid_cosine_shift": round(centroid_shift, 5),
        "mmd_squared": round(mmd_sq, 5),
    }


def _js_divergence(p_counts: np.ndarray, q_counts: np.ndarray) -> float:
    p = (p_counts + EPS) / (p_counts.sum() + EPS * len(p_counts))
    q = (q_counts + EPS) / (q_counts.sum() + EPS * len(q_counts))
    return float(jensenshannon(p, q) ** 2)


def run_temporal_drift_monitoring(
    test_df: pd.DataFrame,
    monitor_df: pd.DataFrame,
    emb_test: np.ndarray,
    emb_monitor: np.ndarray,
    bundle: TrainedChampionBundle,
    psi_amber: float = 0.10,
    psi_red: float = 0.25,
    emb_amber: float = 0.04,
    emb_red: float = 0.08,
) -> dict[str, Any]:
    """Replay monitoring cohorts month-by-month against out-of-time test reference."""
    label_to_idx = {c: i for i, c in enumerate(bundle.class_names)}
    n_classes = len(bundle.class_names)

    # Reference baseline metrics on out-of-time test split
    test_texts = test_df["narrative_clean"].tolist()
    test_struct = get_structural_matrix(test_df)
    ref_probs = bundle.calibrator.transform(
        bundle.model.predict_proba(test_texts, emb_test, test_struct)
    )
    ref_preds = np.argmax(ref_probs, axis=1)
    ref_true = test_df["target_product"].map(label_to_idx).to_numpy(dtype=int)
    ref_macro_f1 = float(f1_score(ref_true, ref_preds, average="macro"))
    ref_pred_dist = np.bincount(ref_preds, minlength=n_classes).astype(float)
    ref_true_dist = np.bincount(ref_true, minlength=n_classes).astype(float)

    # Predict entire monitoring cohort once
    mon_texts = monitor_df["narrative_clean"].tolist()
    mon_struct = get_structural_matrix(monitor_df)
    mon_probs = bundle.calibrator.transform(
        bundle.model.predict_proba(mon_texts, emb_monitor, mon_struct)
    )
    mon_sets = bundle.conformal.predict_sets(mon_probs)
    mon_preds = np.argmax(mon_probs, axis=1)
    mon_confs = np.max(mon_probs, axis=1)
    mon_true = monitor_df["target_product"].map(label_to_idx).to_numpy(dtype=int)

    # OOD distances on monitor cohort
    mon_ood_dists = 1.0 - np.max(emb_monitor @ bundle.ood_centroids.T, axis=1)

    months = sorted(monitor_df["year_month"].unique().tolist())
    monthly_rows: list[dict[str, Any]] = []
    alerts: list[dict[str, Any]] = []

    max_feature_psi = 0.0
    max_emb_shift = 0.0
    max_f1_drop = 0.0

    for ym in months:
        mask = (monitor_df["year_month"] == ym).to_numpy()
        idx = np.where(mask)[0]
        if len(idx) < 15:
            continue

        sub_df = monitor_df.iloc[idx]
        sub_emb = emb_monitor[idx]
        sub_true = mon_true[idx]
        sub_preds = mon_preds[idx]
        sub_confs = mon_confs[idx]
        sub_sets = [mon_sets[i] for i in idx]
        sub_ood = mon_ood_dists[idx]

        psi_words = compute_numeric_psi(
            test_df["word_count"].to_numpy(dtype=float),
            sub_df["word_count"].to_numpy(dtype=float),
        )
        psi_redaction = compute_numeric_psi(
            test_df["redaction_ratio"].to_numpy(dtype=float),
            sub_df["redaction_ratio"].to_numpy(dtype=float),
        )
        psi_channel = compute_categorical_psi(test_df["submitted_via"], sub_df["submitted_via"])
        month_max_psi = max(psi_words, psi_redaction, psi_channel)

        emb_drift = compute_embedding_drift(emb_test, sub_emb)
        pred_dist = np.bincount(sub_preds, minlength=n_classes).astype(float)
        true_dist = np.bincount(sub_true, minlength=n_classes).astype(float)
        pred_js = _js_divergence(ref_pred_dist, pred_dist)
        label_js = _js_divergence(ref_true_dist, true_dist)

        month_f1 = float(f1_score(sub_true, sub_preds, average="macro", zero_division=0))
        f1_drop = max(0.0, ref_macro_f1 - month_f1)
        coverage = float(np.mean([int(sub_true[i]) in sub_sets[i] for i in range(len(idx))]))
        abstain_rate = float(
            np.mean(
                [
                    (len(sub_sets[i]) > 1)
                    or (sub_confs[i] < bundle.confidence_floor)
                    or (sub_ood[i] > bundle.ood_threshold)
                    for i in range(len(idx))
                ]
            )
        )
        ood_rate = float(np.mean(sub_ood > bundle.ood_threshold))

        max_feature_psi = max(max_feature_psi, month_max_psi)
        max_emb_shift = max(max_emb_shift, emb_drift["centroid_cosine_shift"])
        max_f1_drop = max(max_f1_drop, f1_drop)

        status = "GREEN"
        if month_max_psi >= psi_red or emb_drift["centroid_cosine_shift"] >= emb_red or f1_drop >= 0.08:
            status = "RED"
        elif (
            month_max_psi >= psi_amber
            or emb_drift["centroid_cosine_shift"] >= emb_amber
            or f1_drop >= 0.04
        ):
            status = "AMBER"

        if status != "GREEN":
            reasons = []
            if month_max_psi >= psi_amber:
                reasons.append(f"Feature PSI={month_max_psi:.3f}")
            if emb_drift["centroid_cosine_shift"] >= emb_amber:
                reasons.append(f"Embedding shift={emb_drift['centroid_cosine_shift']:.4f}")
            if f1_drop >= 0.04:
                reasons.append(f"Macro-F1 drop=-{f1_drop:.3f}")
            alerts.append(
                {
                    "year_month": ym,
                    "severity": status,
                    "summary": "; ".join(reasons),
                }
            )

        monthly_rows.append(
            {
                "year_month": ym,
                "count": int(len(idx)),
                "macro_f1": round(month_f1, 4),
                "f1_delta_vs_ref": round(month_f1 - ref_macro_f1, 4),
                "conformal_coverage": round(coverage, 4),
                "abstention_rate": round(abstain_rate, 4),
                "ood_rate": round(ood_rate, 4),
                "mean_confidence": round(float(sub_confs.mean()), 4),
                "psi_word_count": round(psi_words, 4),
                "psi_redaction": round(psi_redaction, 4),
                "psi_channel": round(psi_channel, 4),
                "max_feature_psi": round(month_max_psi, 4),
                "embedding_centroid_shift": emb_drift["centroid_cosine_shift"],
                "embedding_mmd_sq": emb_drift["mmd_squared"],
                "prediction_js_div": round(pred_js, 4),
                "label_js_div": round(label_js, 4),
                "status": status,
            }
        )

    return {
        "reference_macro_f1": round(ref_macro_f1, 4),
        "months_monitored": len(monthly_rows),
        "max_feature_psi": round(max_feature_psi, 4),
        "max_embedding_drift": round(max_emb_shift, 5),
        "max_f1_degradation": round(max_f1_drop, 4),
        "monthly_series": monthly_rows,
        "alerts": alerts,
    }
