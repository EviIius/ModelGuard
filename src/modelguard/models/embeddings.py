"""CPU-optimized ONNX dense text embeddings with disk caching and offline test fallback."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize


class EmbeddingEncoder(Protocol):
    model_name: str
    dimension: int

    def encode(self, texts: list[str], cache_key: str | None = None) -> np.ndarray: ...


class FastEmbedEncoder:
    """ONNX-accelerated dense sentence embeddings via fastembed with length-sorted batching & disk cache."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        cache_dir: str | Path = "artifacts/embeddings",
        batch_size: int = 32,
        max_chars: int = 512,
        threads: int = 2,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.batch_size = batch_size
        self.max_chars = max_chars
        self.threads = threads
        self._model = None
        self.dimension = 384

    def _get_model(self):
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name, threads=self.threads)
        return self._model

    def _compute_hash(self, texts: list[str], cache_key: str) -> str:
        h = hashlib.sha256()
        h.update(self.model_name.encode("utf-8"))
        h.update(cache_key.encode("utf-8"))
        h.update(str(len(texts)).encode("utf-8"))
        h.update(str(self.max_chars).encode("utf-8"))
        for idx in (0, len(texts) // 2, max(len(texts) - 1, 0)):
            if texts:
                h.update(texts[idx][:200].encode("utf-8", errors="ignore"))
        return h.hexdigest()[:16]

    def encode(self, texts: list[str], cache_key: str | None = None) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)

        cache_path: Path | None = None
        if cache_key is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            digest = self._compute_hash(texts, cache_key)
            cache_path = self.cache_dir / f"{cache_key}_{digest}.npy"
            if cache_path.exists():
                arr = np.load(cache_path)
                if arr.shape[0] == len(texts):
                    self.dimension = int(arr.shape[1])
                    return arr.astype(np.float32, copy=False)

        model = self._get_model()
        clipped = [t[: self.max_chars] for t in texts]
        # Length-sort before batching to minimize ONNX padding waste on CPU, then restore original order
        order = np.argsort([len(t) for t in clipped])
        sorted_texts = [clipped[int(i)] for i in order]
        vectors = list(model.embed(sorted_texts, batch_size=self.batch_size))
        sorted_arr = np.vstack(vectors).astype(np.float32)

        arr = np.empty_like(sorted_arr)
        arr[order] = sorted_arr
        arr = normalize(arr, norm="l2", axis=1).astype(np.float32)
        self.dimension = int(arr.shape[1])

        if cache_path is not None:
            np.save(cache_path, arr)
        return arr


class HashingEmbeddingEncoder:
    """Fast, deterministic offline embedding encoder for unit tests & air-gapped CI."""

    def __init__(self, dimension: int = 64) -> None:
        self.model_name = "offline-hashing-encoder"
        self.dimension = dimension
        self._vectorizer = HashingVectorizer(
            n_features=dimension,
            ngram_range=(1, 2),
            alternate_sign=True,
            norm="l2",
        )

    def encode(self, texts: list[str], cache_key: str | None = None) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        mat = self._vectorizer.transform(texts).toarray().astype(np.float32)
        return normalize(mat, norm="l2", axis=1).astype(np.float32)
