"""Lightweight BERTopic-style emerging theme discovery using BGE embeddings + c-TF-IDF."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer

STOP_CUSTOM = {
    "xxxx",
    "xx",
    "xxx",
    "xxxxxxxx",
    "account",
    "company",
    "told",
    "said",
    "called",
    "received",
    "letter",
    "sent",
    "asked",
    "time",
    "days",
    "back",
    "make",
    "would",
    "could",
    "also",
    "never",
    "even",
    "still",
    "since",
}


@dataclass
class TopicIndex:
    centroids: np.ndarray
    topics: list[dict[str, Any]]

    def nearest_topic(self, embedding: np.ndarray) -> dict[str, Any]:
        sims = (embedding.reshape(1, -1) @ self.centroids.T).ravel()
        idx = int(np.argmax(sims))
        topic = self.topics[idx]
        return {
            "topic_id": topic["topic_id"],
            "label": topic["label"],
            "keywords": topic["keywords"][:5],
            "similarity": round(float(sims[idx]), 4),
        }


def _strip_redactions(text: str) -> str:
    return re.sub(r"\bX{2,}\b", " ", text, flags=re.IGNORECASE)


def discover_emerging_themes(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    n_topics: int = 10,
    seed: int = 42,
) -> tuple[TopicIndex, list[dict[str, Any]]]:
    """Cluster embeddings and rank emerging themes by growth from reference to recent monitoring."""
    n_samples = len(df)
    k = max(3, min(n_topics, n_samples // 15))
    n_comp = min(20, embeddings.shape[1], max(2, n_samples - 1))

    pca = PCA(n_components=n_comp, random_state=seed)
    reduced = pca.fit_transform(embeddings)

    kmeans = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=512, n_init=5)
    labels = kmeans.fit_predict(reduced)

    # c-TF-IDF per cluster
    cleaned_texts = [_strip_redactions(t) for t in df["narrative_clean"].tolist()]
    cluster_docs: list[str] = []
    for c in range(k):
        docs_c = [cleaned_texts[i] for i in range(n_samples) if labels[i] == c]
        cluster_docs.append(" ".join(docs_c))

    cv = CountVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        min_df=1,
        max_features=8000,
        token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",
    )
    tf_mat = cv.fit_transform(cluster_docs).toarray().astype(np.float64)
    vocab = cv.get_feature_names_out()

    # Class-based IDF: log(1 + avg_words_per_cluster / total_term_freq)
    term_totals = tf_mat.sum(axis=0) + 1e-9
    avg_cluster_len = float(tf_mat.sum(axis=1).mean())
    idf = np.log1p(avg_cluster_len / term_totals)
    row_sums = np.maximum(tf_mat.sum(axis=1, keepdims=True), 1.0)
    ctfidf = (tf_mat / row_sums) * idf

    # Compare prevalence in reference period (train+cal+test) vs recent monitoring period
    is_monitor = (df["split"] == "monitor").to_numpy()
    if not is_monitor.any():
        # Fallback to second half of timeline if no monitor rows
        midpoint = n_samples // 2
        is_monitor = np.arange(n_samples) >= midpoint
    is_ref = ~is_monitor
    n_ref = max(int(is_ref.sum()), 1)
    n_mon = max(int(is_monitor.sum()), 1)

    centroids = np.zeros((k, embeddings.shape[1]), dtype=np.float32)
    topic_records: list[dict[str, Any]] = []

    for c in range(k):
        mask = labels == c
        if not mask.any():
            continue
        vec = embeddings[mask].mean(axis=0)
        centroids[c] = vec / max(float(np.linalg.norm(vec)), 1e-8)

        # Extract top distinctive non-stopword keywords
        order = np.argsort(-ctfidf[c])
        keywords: list[str] = []
        for idx in order:
            term = str(vocab[idx])
            parts = set(term.split())
            if parts & STOP_CUSTOM:
                continue
            keywords.append(term)
            if len(keywords) >= 6:
                break

        dominant_product = str(df.loc[mask, "target_product"].mode().iloc[0])
        ref_share = float((mask & is_ref).sum() / n_ref)
        mon_share = float((mask & is_monitor).sum() / n_mon)
        growth_pp = (mon_share - ref_share) * 100.0
        rel_growth = ((mon_share - ref_share) / max(ref_share, 0.005)) * 100.0

        # Pick representative complaint closest to cluster centroid
        cluster_indices = np.where(mask)[0]
        sims = embeddings[cluster_indices] @ centroids[c]
        rep_idx = int(cluster_indices[int(np.argmax(sims))])
        snippet = df.iloc[rep_idx]["narrative_clean"][:220].strip()
        if len(df.iloc[rep_idx]["narrative_clean"]) > 220:
            snippet += "..."

        label_terms = " / ".join(kw.title() for kw in keywords[:3]) if keywords else f"Cluster {c}"
        topic_records.append(
            {
                "topic_id": int(c),
                "label": label_terms,
                "dominant_product": dominant_product,
                "keywords": keywords,
                "total_docs": int(mask.sum()),
                "reference_share_pct": round(ref_share * 100.0, 2),
                "monitor_share_pct": round(mon_share * 100.0, 2),
                "growth_pp": round(growth_pp, 2),
                "relative_growth_pct": round(rel_growth, 1),
                "status": (
                    "EMERGING"
                    if growth_pp >= 1.5
                    else ("DECLINING" if growth_pp <= -1.5 else "STABLE")
                ),
                "representative_snippet": snippet,
            }
        )

    # Sort by growth descending so fastest-growing emerging themes surface first
    topic_records.sort(key=lambda r: r["growth_pp"], reverse=True)
    # Re-align centroid matrix order with sorted topic_records
    sorted_centroids = np.vstack([centroids[r["topic_id"]] for r in topic_records]).astype(np.float32)
    for new_id, rec in enumerate(topic_records):
        rec["topic_id"] = new_id

    return TopicIndex(centroids=sorted_centroids, topics=topic_records), topic_records
