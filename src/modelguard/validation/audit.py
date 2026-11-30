"""Sub-population slice disparity audit and perturbation/robustness stress tests."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from modelguard.data.preprocess import compute_text_features
from modelguard.models.calibration import compute_reliability_curve
from modelguard.models.challengers import STRUCTURAL_COLUMNS, get_structural_matrix
from modelguard.models.embeddings import EmbeddingEncoder
from modelguard.models.registry import TrainedChampionBundle

SLICE_DIMENSIONS = [
    ("submitted_via", "Submission Channel"),
    ("length_bucket", "Narrative Length"),
    ("region", "Geographic Region"),
    ("redaction_bucket", "CFPB Redaction Density"),
]


def run_slice_audit(
    test_df: pd.DataFrame,
    probs_test: np.ndarray,
    pred_sets_test: list[list[int]],
    bundle: TrainedChampionBundle,
    min_slice_support: int = 30,
) -> dict[str, Any]:
    """Audit performance parity and abstention behavior across operational complaint slices."""
    label_to_idx = {c: i for i, c in enumerate(bundle.class_names)}
    y_true = test_df["target_product"].map(label_to_idx).to_numpy(dtype=int)
    y_pred = np.argmax(probs_test, axis=1)
    top_confs = np.max(probs_test, axis=1)
    overall_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    slices_out: list[dict[str, Any]] = []
    worst_gap = 0.0
    worst_slice_label = "None"

    for col, dim_label in SLICE_DIMENSIONS:
        if col not in test_df.columns:
            continue
        for val, group in test_df.groupby(col, observed=False):
            idx = group.index.to_numpy()
            if len(idx) < min_slice_support:
                continue
            sub_y = y_true[idx]
            sub_p = y_pred[idx]
            sub_probs = probs_test[idx]
            sub_sets = [pred_sets_test[int(i)] for i in idx]

            # Evaluate macro-F1 over classes actually present in this slice
            present_labels = sorted(set(sub_y.tolist()))
            s_f1 = float(
                f1_score(sub_y, sub_p, labels=present_labels, average="macro", zero_division=0)
            )
            s_acc = float(accuracy_score(sub_y, sub_p))
            s_ece, _ = compute_reliability_curve(sub_y, sub_probs, n_bins=5)
            s_cov = float(np.mean([int(sub_y[j]) in sub_sets[j] for j in range(len(idx))]))
            s_abstain = float(
                np.mean(
                    [
                        (len(sub_sets[j]) > 1) or (top_confs[idx[j]] < bundle.confidence_floor)
                        for j in range(len(idx))
                    ]
                )
            )
            gap = overall_f1 - s_f1
            if gap > worst_gap:
                worst_gap = gap
                worst_slice_label = f"{dim_label}: {val}"

            slices_out.append(
                {
                    "dimension": dim_label,
                    "slice_value": str(val),
                    "support": int(len(idx)),
                    "macro_f1": round(s_f1, 4),
                    "f1_gap_vs_overall": round(gap, 4),
                    "accuracy": round(s_acc, 4),
                    "ece": round(s_ece, 4),
                    "conformal_coverage": round(s_cov, 4),
                    "abstention_rate": round(s_abstain, 4),
                }
            )

    slices_out.sort(key=lambda r: (r["dimension"], -r["f1_gap_vs_overall"]))
    return {
        "overall_macro_f1": round(overall_f1, 4),
        "max_slice_f1_gap": round(max(0.0, worst_gap), 4),
        "worst_slice": worst_slice_label,
        "min_slice_support": min_slice_support,
        "slices": slices_out,
    }


def _inject_typos(text: str, rng: np.random.Generator, rate: float = 0.05) -> str:
    words = text.split()
    out: list[str] = []
    for w in words:
        if len(w) >= 5 and w.isalpha() and rng.random() < rate:
            pos = int(rng.integers(1, len(w) - 2))
            chars = list(w)
            chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]
            out.append("".join(chars))
        else:
            out.append(w)
    return " ".join(out)


def _strip_case_and_punct(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]", " ", text.lower())


def _remove_redactions(text: str) -> str:
    cleaned = re.sub(r"\bX{2,}\b", "", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", cleaned).strip() or text


def _truncate_half(text: str) -> str:
    words = text.split()
    keep = max(12, len(words) // 2)
    return " ".join(words[:keep])


def run_perturbation_stress_tests(
    test_df: pd.DataFrame,
    bundle: TrainedChampionBundle,
    encoder: EmbeddingEncoder,
    sample_size: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """Stress-test prediction stability under typos, formatting, redaction removal, and truncation."""
    rng = np.random.default_rng(seed)
    n = min(sample_size, len(test_df))
    sample_df = test_df.sample(n=n, random_state=seed).reset_index(drop=True)
    label_to_idx = {c: i for i, c in enumerate(bundle.class_names)}
    y_true = sample_df["target_product"].map(label_to_idx).to_numpy(dtype=int)

    base_texts = sample_df["narrative_clean"].tolist()
    base_emb = encoder.encode(base_texts) if bundle.model.uses_embeddings else None
    base_struct = get_structural_matrix(sample_df)
    base_probs = bundle.calibrator.transform(
        bundle.model.predict_proba(base_texts, base_emb, base_struct)
    )
    base_preds = np.argmax(base_probs, axis=1)
    base_f1 = float(f1_score(y_true, base_preds, average="macro", zero_division=0))

    perturbations = [
        (
            "typo_noise_5pct",
            "Typo Injection (5% adjacent character swaps)",
            [_inject_typos(t, rng, rate=0.05) for t in base_texts],
        ),
        (
            "case_and_punct_strip",
            "Case & Punctuation Stripping",
            [_strip_case_and_punct(t) for t in base_texts],
        ),
        (
            "redaction_mask_removal",
            "CFPB Redaction Token Removal (XXXX stripped)",
            [_remove_redactions(t) for t in base_texts],
        ),
        (
            "narrative_truncation_50pct",
            "Narrative Truncation (first 50% of words)",
            [_truncate_half(t) for t in base_texts],
        ),
    ]

    results: list[dict[str, Any]] = []
    worst_non_trunc_flip = 0.0

    for key, label, pert_texts in perturbations:
        pert_emb = encoder.encode(pert_texts) if bundle.model.uses_embeddings else None
        pert_feat_df = compute_text_features(pd.Series(pert_texts))
        pert_struct = pert_feat_df[STRUCTURAL_COLUMNS].to_numpy(dtype=np.float32)
        pert_probs = bundle.calibrator.transform(
            bundle.model.predict_proba(pert_texts, pert_emb, pert_struct)
        )
        pert_preds = np.argmax(pert_probs, axis=1)

        flip_rate = float(np.mean(pert_preds != base_preds))
        pert_f1 = float(f1_score(y_true, pert_preds, average="macro", zero_division=0))
        f1_delta = pert_f1 - base_f1
        mean_prob_shift = float(np.mean(np.abs(pert_probs - base_probs).max(axis=1)))

        if key != "narrative_truncation_50pct":
            worst_non_trunc_flip = max(worst_non_trunc_flip, flip_rate)

        results.append(
            {
                "test_key": key,
                "label": label,
                "sample_size": int(n),
                "flip_rate": round(flip_rate, 4),
                "perturbed_macro_f1": round(pert_f1, 4),
                "f1_delta": round(f1_delta, 4),
                "mean_max_prob_shift": round(mean_prob_shift, 4),
            }
        )

    return {
        "sample_size": int(n),
        "baseline_sample_macro_f1": round(base_f1, 4),
        "worst_invariance_flip_rate": round(worst_non_trunc_flip, 4),
        "tests": results,
    }
