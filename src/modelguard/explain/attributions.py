"""Token-level log-odds / occlusion attributions and semantic OOD anomaly scoring."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from modelguard.models.challengers import (
    BaseComplaintModel,
    HybridLexicalSemanticModel,
    TfidfLinearSVCModel,
    TfidfLogRegModel,
)


def score_ood_distance(
    embedding: np.ndarray,
    centroids: np.ndarray,
    cal_distances: np.ndarray,
) -> dict[str, float]:
    """Compute minimum cosine distance to class centroids and empirical calibration percentile."""
    vec = embedding.reshape(1, -1)
    sims = (vec @ centroids.T).ravel()
    min_dist = float(1.0 - np.max(sims))
    pct = float(np.mean(cal_distances <= min_dist) * 100.0) if len(cal_distances) > 0 else 50.0
    return {
        "cosine_distance": round(min_dist, 4),
        "calibration_percentile": round(pct, 1),
    }


def _extract_linear_word_attributions(
    lexical_model: TfidfLogRegModel | TfidfLinearSVCModel,
    text: str,
    target_class_idx: int,
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """Compute exact per-term TF-IDF * linear coefficient contributions for the predicted class."""
    word_vec = lexical_model.vectorizer.transformer_list[0][1]
    n_word_feats = len(word_vec.get_feature_names_out())
    x_word = word_vec.transform([text])

    if isinstance(lexical_model, TfidfLinearSVCModel):
        fold_coefs = [
            cc.estimator.coef_[target_class_idx, :n_word_feats]
            for cc in lexical_model.clf.calibrated_classifiers_
        ]
        coefs = np.mean(fold_coefs, axis=0)
    else:
        coefs = lexical_model.clf.coef_[target_class_idx, :n_word_feats]

    feature_names = word_vec.get_feature_names_out()

    coo = x_word.tocoo()
    scored: list[tuple[str, float]] = []
    for col, val in zip(coo.col, coo.data, strict=True):
        contrib = float(val * coefs[col])
        if abs(contrib) > 1e-4:
            scored.append((str(feature_names[col]), contrib))

    scored.sort(key=lambda pair: abs(pair[1]), reverse=True)
    top = scored[:top_k]
    return [
        {
            "term": term,
            "weight": round(weight, 4),
            "direction": "supporting" if weight >= 0 else "opposing",
        }
        for term, weight in top
    ]


def _extract_occlusion_attributions(
    model: BaseComplaintModel,
    text: str,
    target_class_idx: int,
    base_prob: float,
    encoder_fn: Any | None = None,
    top_k: int = 6,
) -> list[dict[str, Any]]:
    """Fallback phrase-level occlusion attribution when model lacks linear TF-IDF weights."""
    tokens = re.findall(r"[A-Za-z][A-Za-z'-]{2,}", text)
    unique_terms = list(dict.fromkeys(t.lower() for t in tokens))[:20]
    if not unique_terms:
        return []

    occluded_texts = [
        re.sub(rf"\b{re.escape(term)}\b", "", text, flags=re.IGNORECASE) for term in unique_terms
    ]
    embs = encoder_fn(occluded_texts) if (model.uses_embeddings and encoder_fn is not None) else None
    probs = model.predict_proba(occluded_texts, embeddings=embs)[:, target_class_idx]
    deltas = base_prob - probs

    scored = sorted(
        zip(unique_terms, deltas.tolist(), strict=True),
        key=lambda pair: abs(pair[1]),
        reverse=True,
    )[:top_k]
    return [
        {
            "term": term,
            "weight": round(float(delta), 4),
            "direction": "supporting" if delta >= 0 else "opposing",
        }
        for term, delta in scored
    ]


def explain_complaint(
    model: BaseComplaintModel,
    text: str,
    target_class_idx: int,
    base_prob: float,
    encoder_fn: Any | None = None,
    top_k: int = 8,
) -> dict[str, Any]:
    """Return top positive/negative term attributions and highlighted character spans."""
    if isinstance(model, (TfidfLogRegModel, TfidfLinearSVCModel)):
        method = "exact_linear_tfidf"
        attributions = _extract_linear_word_attributions(model, text, target_class_idx, top_k=top_k)
    elif isinstance(model, HybridLexicalSemanticModel):
        method = "exact_hybrid_lexical_tfidf"
        attributions = _extract_linear_word_attributions(
            model.lexical_model, text, target_class_idx, top_k=top_k
        )
    else:
        method = "term_occlusion"
        attributions = _extract_occlusion_attributions(
            model, text, target_class_idx, base_prob, encoder_fn=encoder_fn, top_k=top_k
        )

    # Locate non-overlapping character spans in the original complaint for UI inline highlighting
    spans: list[dict[str, Any]] = []
    occupied = np.zeros(len(text), dtype=bool)
    for item in attributions:
        pattern = re.compile(rf"\b{re.escape(item['term'])}\b", re.IGNORECASE)
        for match in pattern.finditer(text):
            s, e = match.span()
            if not occupied[s:e].any():
                occupied[s:e] = True
                spans.append(
                    {
                        "start": s,
                        "end": e,
                        "text": text[s:e],
                        "term": item["term"],
                        "weight": item["weight"],
                        "direction": item["direction"],
                    }
                )
                if len(spans) >= 18:
                    break
        if len(spans) >= 18:
            break

    spans.sort(key=lambda sp: sp["start"])
    return {
        "method": method,
        "top_terms": attributions,
        "highlight_spans": spans,
    }
