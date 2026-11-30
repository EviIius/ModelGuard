"""Pydantic v2 API contracts for ModelGuard live triage and governance endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    narrative: str = Field(
        ...,
        min_length=15,
        max_length=10000,
        description="Synthetic consumer financial complaint narrative to classify and audit.",
    )
    conformal_alpha: float | None = Field(
        default=None,
        ge=0.01,
        le=0.5,
        description="Optional override information note (uses calibrated bundle alpha by default).",
    )


class ClassProbability(BaseModel):
    product: str
    probability: float
    in_conformal_set: bool


class TokenAttribution(BaseModel):
    term: str
    weight: float
    direction: Literal["supporting", "opposing"]


class HighlightSpan(BaseModel):
    start: int
    end: int
    text: str
    term: str
    weight: float
    direction: Literal["supporting", "opposing"]


class OodAssessment(BaseModel):
    cosine_distance: float
    threshold: float
    calibration_percentile: float
    is_ood: bool


class NearestTheme(BaseModel):
    topic_id: int
    label: str
    keywords: list[str]
    similarity: float


class PredictResponse(BaseModel):
    champion_model: str
    predicted_product: str
    confidence: float
    routing_decision: Literal["AUTO_ROUTE", "ABSTAIN_HUMAN_REVIEW"]
    routing_reasons: list[str]
    conformal_alpha: float
    conformal_prediction_set: list[str]
    probabilities: list[ClassProbability]
    ood_assessment: OodAssessment
    explanation_method: str
    top_terms: list[TokenAttribution]
    highlight_spans: list[HighlightSpan]
    nearest_theme: NearestTheme | None = None
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    version: str
    champion_model: str | None
    governance_rating: str | None
    governance_decision: str | None
    live_inference_ready: bool
