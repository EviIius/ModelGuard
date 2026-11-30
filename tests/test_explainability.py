"""Tests for token-level explainability attributions and OOD distance scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

from modelguard.explain.attributions import explain_complaint, score_ood_distance
from modelguard.models.challengers import TfidfLogRegModel


def test_linear_tfidf_explainability_and_spans(processed_synthetic_df: pd.DataFrame) -> None:
    train = processed_synthetic_df[processed_synthetic_df["split"] == "train"]
    classes = sorted(train["target_product"].unique().tolist())
    label_to_idx = {c: i for i, c in enumerate(classes)}
    y = train["target_product"].map(label_to_idx).to_numpy()

    model = TfidfLogRegModel(max_word=1000, max_char=500, seed=42).fit(
        train["narrative_clean"].tolist(), y
    )
    sample = "My mortgage servicer misapplied my escrow payment and threatened foreclosure on my home loan."
    probs = model.predict_proba([sample])[0]
    top_idx = int(np.argmax(probs))

    exp = explain_complaint(model, sample, top_idx, float(probs[top_idx]), top_k=6)
    assert exp["method"] == "exact_linear_tfidf"
    assert len(exp["top_terms"]) > 0
    assert len(exp["highlight_spans"]) > 0
    for span in exp["highlight_spans"]:
        assert sample[span["start"] : span["end"]] == span["text"]


def test_ood_scorer_flags_orthogonal_embedding() -> None:
    centroids = np.eye(4, dtype=np.float32)
    cal_dists = np.linspace(0.05, 0.25, 100)

    in_dist = np.array([0.98, 0.1, 0.1, 0.1], dtype=np.float32)
    in_dist /= np.linalg.norm(in_dist)
    out_dist = np.array([-0.5, -0.5, -0.5, -0.5], dtype=np.float32)
    out_dist /= np.linalg.norm(out_dist)

    s_in = score_ood_distance(in_dist, centroids, cal_dists)
    s_out = score_ood_distance(out_dist, centroids, cal_dists)
    assert s_out["cosine_distance"] > s_in["cosine_distance"]
    assert s_out["calibration_percentile"] >= 99.0
