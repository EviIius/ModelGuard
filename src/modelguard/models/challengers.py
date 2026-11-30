"""Champion & Challenger financial complaint NLP model implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

STRUCTURAL_COLUMNS = [
    "char_count",
    "word_count",
    "redaction_ratio",
    "uppercase_ratio",
    "has_currency_mention",
    "has_date_mention",
]


class BaseComplaintModel(ABC):
    """Common interface for all Champion/Challenger models."""

    name: str
    display_name: str
    family: str
    uses_embeddings: bool = False
    supports_exact_token_attribution: bool = False

    @abstractmethod
    def fit(
        self,
        texts: list[str],
        y: np.ndarray,
        embeddings: np.ndarray | None = None,
        structural: np.ndarray | None = None,
    ) -> BaseComplaintModel: ...

    @abstractmethod
    def predict_proba(
        self,
        texts: list[str],
        embeddings: np.ndarray | None = None,
        structural: np.ndarray | None = None,
    ) -> np.ndarray: ...


def _build_tfidf_union(max_word: int = 25000, max_char: int = 15000) -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=max_word,
                    min_df=2,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=max_char,
                    min_df=3,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


class TfidfLogRegModel(BaseComplaintModel):
    """Baseline: Word + Char TF-IDF with class-balanced L2 Logistic Regression."""

    name = "tfidf_logreg"
    display_name = "TF-IDF + Logistic Regression (Baseline)"
    family = "Lexical Linear"
    uses_embeddings = False
    supports_exact_token_attribution = True

    def __init__(
        self, max_word: int = 25000, max_char: int = 15000, c_reg: float = 2.0, seed: int = 42
    ) -> None:
        self.vectorizer = _build_tfidf_union(max_word, max_char)
        self.clf = LogisticRegression(
            C=c_reg,
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        )

    def fit(
        self,
        texts: list[str],
        y: np.ndarray,
        embeddings: np.ndarray | None = None,
        structural: np.ndarray | None = None,
    ) -> TfidfLogRegModel:
        x = self.vectorizer.fit_transform(texts)
        self.clf.fit(x, y)
        return self

    def predict_proba(
        self,
        texts: list[str],
        embeddings: np.ndarray | None = None,
        structural: np.ndarray | None = None,
    ) -> np.ndarray:
        x = self.vectorizer.transform(texts)
        return self.clf.predict_proba(x)


class TfidfLinearSVCModel(BaseComplaintModel):
    """Challenger 1: Word + Char TF-IDF with Calibrated LinearSVC."""

    name = "tfidf_linearsvc"
    display_name = "TF-IDF + Calibrated LinearSVC"
    family = "Lexical Margin"
    uses_embeddings = False
    supports_exact_token_attribution = True

    def __init__(self, max_word: int = 25000, max_char: int = 15000, seed: int = 42) -> None:
        self.vectorizer = _build_tfidf_union(max_word, max_char)
        base = LinearSVC(C=0.8, class_weight="balanced", random_state=seed)
        self.clf = CalibratedClassifierCV(base, method="sigmoid", cv=3)

    def fit(
        self,
        texts: list[str],
        y: np.ndarray,
        embeddings: np.ndarray | None = None,
        structural: np.ndarray | None = None,
    ) -> TfidfLinearSVCModel:
        x = self.vectorizer.fit_transform(texts)
        self.clf.fit(x, y)
        return self

    def predict_proba(
        self,
        texts: list[str],
        embeddings: np.ndarray | None = None,
        structural: np.ndarray | None = None,
    ) -> np.ndarray:
        x = self.vectorizer.transform(texts)
        return self.clf.predict_proba(x)


class EmbeddingLogRegModel(BaseComplaintModel):
    """Challenger 2: Pretrained MiniLM-L6-v2 dense embeddings + L2 Logistic Regression."""

    name = "embed_logreg"
    display_name = "MiniLM-L6-v2 Embeddings + Logistic Regression"
    family = "Semantic Linear"
    uses_embeddings = True
    supports_exact_token_attribution = False

    def __init__(self, c_reg: float = 3.0, seed: int = 42) -> None:
        self.clf = LogisticRegression(
            C=c_reg,
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        )

    def fit(
        self,
        texts: list[str],
        y: np.ndarray,
        embeddings: np.ndarray | None = None,
        structural: np.ndarray | None = None,
    ) -> EmbeddingLogRegModel:
        if embeddings is None:
            raise ValueError("EmbeddingLogRegModel requires precomputed embeddings.")
        self.clf.fit(embeddings, y)
        return self

    def predict_proba(
        self,
        texts: list[str],
        embeddings: np.ndarray | None = None,
        structural: np.ndarray | None = None,
    ) -> np.ndarray:
        if embeddings is None:
            raise ValueError("EmbeddingLogRegModel requires embeddings for inference.")
        return self.clf.predict_proba(embeddings)


class EmbeddingLightGBMModel(BaseComplaintModel):
    """Challenger 3: Dense MiniLM embeddings + structural narrative features + LightGBM."""

    name = "embed_lgbm"
    display_name = "MiniLM-L6-v2 Embeddings + LightGBM"
    family = "Semantic GBDT"
    uses_embeddings = True
    supports_exact_token_attribution = False

    def __init__(self, seed: int = 42) -> None:
        self.scaler = StandardScaler()
        self.seed = seed
        self.clf: lgb.LGBMClassifier | None = None
        self.use_structural = False

    def _combine(
        self, embeddings: np.ndarray, structural: np.ndarray | None, fit_scaler: bool
    ) -> np.ndarray:
        if structural is None or not self.use_structural:
            return embeddings
        scaled = self.scaler.fit_transform(structural) if fit_scaler else self.scaler.transform(structural)
        return np.hstack([embeddings, scaled.astype(np.float32)])

    def fit(
        self,
        texts: list[str],
        y: np.ndarray,
        embeddings: np.ndarray | None = None,
        structural: np.ndarray | None = None,
    ) -> EmbeddingLightGBMModel:
        if embeddings is None:
            raise ValueError("EmbeddingLightGBMModel requires precomputed embeddings.")
        self.use_structural = structural is not None
        x = self._combine(embeddings, structural, fit_scaler=True)
        n_classes = int(len(np.unique(y)))
        self.clf = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=n_classes,
            n_estimators=180,
            learning_rate=0.07,
            num_leaves=31,
            subsample_for_bin=20000,
            colsample_bytree=0.7,
            subsample=0.85,
            class_weight="balanced",
            random_state=self.seed,
            n_jobs=-1,
            verbose=-1,
        )
        self.clf.fit(x, y)
        return self

    def predict_proba(
        self,
        texts: list[str],
        embeddings: np.ndarray | None = None,
        structural: np.ndarray | None = None,
    ) -> np.ndarray:
        if embeddings is None or self.clf is None:
            raise ValueError("EmbeddingLightGBMModel is not fitted or missing embeddings.")
        x = self._combine(embeddings, structural, fit_scaler=False)
        return self.clf.predict_proba(x)


class HybridLexicalSemanticModel(BaseComplaintModel):
    """Challenger 4: Calibrated fusion of TF-IDF LogReg (lexical) + MiniLM LogReg (semantic)."""

    name = "hybrid_fusion"
    display_name = "Hybrid Fusion (TF-IDF + MiniLM-L6-v2)"
    family = "Lexical + Semantic Ensemble"
    uses_embeddings = True
    supports_exact_token_attribution = True

    def __init__(
        self,
        lexical_model: TfidfLogRegModel | TfidfLinearSVCModel,
        semantic_model: EmbeddingLogRegModel,
        lexical_weight: float = 0.5,
    ) -> None:
        self.lexical_model = lexical_model
        self.semantic_model = semantic_model
        self.lexical_weight = float(lexical_weight)

    def fit(
        self,
        texts: list[str],
        y: np.ndarray,
        embeddings: np.ndarray | None = None,
        structural: np.ndarray | None = None,
    ) -> HybridLexicalSemanticModel:
        # Components are already trained on the train split; weight tuned separately on calibration split.
        return self

    def tune_blend_weight(
        self,
        texts_cal: list[str],
        embeddings_cal: np.ndarray,
        y_cal: np.ndarray,
    ) -> float:
        """Optimize lexical vs. semantic probability blend weight strictly on the calibration split."""
        p_lex = np.clip(self.lexical_model.predict_proba(texts_cal), 1e-12, 1.0)
        p_sem = np.clip(self.semantic_model.predict_proba(texts_cal, embeddings_cal), 1e-12, 1.0)

        def nll(w_arr: np.ndarray) -> float:
            w = float(w_arr[0])
            blended = w * p_lex + (1.0 - w) * p_sem
            blended = np.clip(blended, 1e-12, 1.0)
            return float(-np.mean(np.log(blended[np.arange(len(y_cal)), y_cal])))

        res = minimize(nll, x0=np.array([0.5]), method="L-BFGS-B", bounds=[(0.1, 0.9)])
        self.lexical_weight = float(res.x[0])
        return self.lexical_weight

    def predict_proba(
        self,
        texts: list[str],
        embeddings: np.ndarray | None = None,
        structural: np.ndarray | None = None,
    ) -> np.ndarray:
        p_lex = self.lexical_model.predict_proba(texts)
        p_sem = self.semantic_model.predict_proba(texts, embeddings)
        return self.lexical_weight * p_lex + (1.0 - self.lexical_weight) * p_sem


def get_structural_matrix(df: Any) -> np.ndarray:
    """Extract numeric structural narrative feature matrix."""
    return df[STRUCTURAL_COLUMNS].to_numpy(dtype=np.float32)
