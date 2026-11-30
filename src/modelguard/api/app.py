"""FastAPI application serving live complaint triage, explainability, and SR 11-7 governance data."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from modelguard import __version__
from modelguard.api.schemas import (
    ClassProbability,
    HealthResponse,
    HighlightSpan,
    NearestTheme,
    OodAssessment,
    PredictRequest,
    PredictResponse,
    TokenAttribution,
)
from modelguard.data.preprocess import compute_text_features
from modelguard.explain.attributions import explain_complaint, score_ood_distance
from modelguard.models.challengers import STRUCTURAL_COLUMNS
from modelguard.models.conformal import make_routing_decision
from modelguard.models.embeddings import EmbeddingEncoder, FastEmbedEncoder, HashingEmbeddingEncoder
from modelguard.models.registry import TrainedChampionBundle, load_champion_bundle
from modelguard.topics.emerging_themes import TopicIndex


class ModelGuardService:
    """Lazy-loading inference & governance state container."""

    def __init__(
        self,
        champion_dir: str | Path | None = None,
        bundle_json_path: str | Path | None = None,
        encoder: EmbeddingEncoder | None = None,
    ) -> None:
        self.champion_dir = Path(
            champion_dir or os.getenv("MODELGUARD_CHAMPION_DIR", "artifacts/champion")
        )
        self.bundle_json_path = Path(
            bundle_json_path
            or os.getenv("MODELGUARD_VALIDATION_BUNDLE", "artifacts/validation_bundle.json")
        )
        self._bundle: TrainedChampionBundle | None = None
        self._topic_index: TopicIndex | None = None
        self._encoder: EmbeddingEncoder | None = encoder
        self._validation_cache: dict[str, Any] | None = None

    def get_validation_bundle(self) -> dict[str, Any]:
        if self._validation_cache is None:
            if not self.bundle_json_path.exists():
                raise HTTPException(
                    status_code=503,
                    detail="Validation bundle not generated yet. Run `modelguard pipeline`.",
                )
            self._validation_cache = json.loads(self.bundle_json_path.read_text(encoding="utf-8"))
        return self._validation_cache

    def get_champion(self) -> TrainedChampionBundle:
        if self._bundle is None:
            try:
                self._bundle = load_champion_bundle(self.champion_dir)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        return self._bundle

    def get_topic_index(self) -> TopicIndex | None:
        if self._topic_index is None:
            path = self.champion_dir / "topic_index.joblib"
            if path.exists():
                self._topic_index = joblib.load(path)
        return self._topic_index

    def get_encoder(self, model_name: str) -> EmbeddingEncoder:
        if self._encoder is None:
            if model_name == "offline-hashing-encoder":
                self._encoder = HashingEmbeddingEncoder(dimension=64)
            else:
                self._encoder = FastEmbedEncoder(model_name=model_name)
        return self._encoder

    def predict(self, narrative: str) -> PredictResponse:
        t0 = time.perf_counter()
        bundle = self.get_champion()
        encoder = self.get_encoder(bundle.embedding_model_name)

        clean_text = " ".join(narrative.strip().split())
        emb = encoder.encode([clean_text])
        feat_df = compute_text_features(pd.Series([clean_text]))
        struct = feat_df[STRUCTURAL_COLUMNS].to_numpy(dtype=np.float32)

        raw_probs = bundle.model.predict_proba([clean_text], emb, struct)
        cal_probs = bundle.calibrator.transform(raw_probs)[0]
        pred_set_indices = bundle.conformal.predict_sets(cal_probs.reshape(1, -1))[0]

        ood = score_ood_distance(emb[0], bundle.ood_centroids, bundle.ood_calibration_distances)
        is_ood = ood["cosine_distance"] > bundle.ood_threshold
        decision, reasons = make_routing_decision(
            probs_row=cal_probs,
            pred_set=pred_set_indices,
            ood_distance=ood["cosine_distance"],
            ood_threshold=bundle.ood_threshold,
            confidence_floor=bundle.confidence_floor,
        )

        top_idx = int(np.argmax(cal_probs))
        explanation = explain_complaint(
            model=bundle.model,
            text=clean_text,
            target_class_idx=top_idx,
            base_prob=float(cal_probs[top_idx]),
            encoder_fn=lambda batch: encoder.encode(batch),
            top_k=8,
        )

        topic_index = self.get_topic_index()
        nearest_theme = (
            NearestTheme(**topic_index.nearest_topic(emb[0])) if topic_index is not None else None
        )

        prob_rows = sorted(
            [
                ClassProbability(
                    product=bundle.class_names[i],
                    probability=round(float(cal_probs[i]), 4),
                    in_conformal_set=i in pred_set_indices,
                )
                for i in range(len(bundle.class_names))
            ],
            key=lambda r: r.probability,
            reverse=True,
        )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PredictResponse(
            champion_model=bundle.champion_display_name,
            predicted_product=bundle.class_names[top_idx],
            confidence=round(float(cal_probs[top_idx]), 4),
            routing_decision=decision,
            routing_reasons=reasons,
            conformal_alpha=bundle.conformal_alpha,
            conformal_prediction_set=[bundle.class_names[i] for i in pred_set_indices],
            probabilities=prob_rows,
            ood_assessment=OodAssessment(
                cosine_distance=ood["cosine_distance"],
                threshold=round(bundle.ood_threshold, 4),
                calibration_percentile=ood["calibration_percentile"],
                is_ood=is_ood,
            ),
            explanation_method=explanation["method"],
            top_terms=[TokenAttribution(**t) for t in explanation["top_terms"]],
            highlight_spans=[HighlightSpan(**sp) for sp in explanation["highlight_spans"]],
            nearest_theme=nearest_theme,
            latency_ms=round(latency_ms, 2),
        )


def create_app(service: ModelGuardService | None = None) -> FastAPI:
    svc = service or ModelGuardService()
    app = FastAPI(
        title="ModelGuard API",
        description="Financial Complaint NLP, Conformal Abstention & SR 11-7 Model Risk Validation Service",
        version=__version__,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        live_ready = (svc.champion_dir / "champion_bundle.joblib").exists()
        champion_name = None
        rating = None
        decision = None
        if svc.bundle_json_path.exists():
            data = svc.get_validation_bundle()
            champion_name = data.get("modeling", {}).get("champion_display_name")
            rating = data.get("governance", {}).get("overall_rating")
            decision = data.get("governance", {}).get("decision")
        return HealthResponse(
            status="ok",
            version=__version__,
            champion_model=champion_name,
            governance_rating=rating,
            governance_decision=decision,
            live_inference_ready=live_ready,
        )

    @app.post("/api/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        return svc.predict(req.narrative)

    @app.get("/api/validation/summary")
    def validation_summary() -> dict[str, Any]:
        return svc.get_validation_bundle()

    @app.get("/api/monitoring/drift")
    def monitoring_drift() -> dict[str, Any]:
        data = svc.get_validation_bundle()
        return data.get("drift", {})

    @app.get("/api/topics")
    def topics() -> list[dict[str, Any]]:
        data = svc.get_validation_bundle()
        return data.get("topics", [])

    @app.get("/api/reports/{report_name}")
    def get_report(report_name: str) -> dict[str, str]:
        data = svc.get_validation_bundle()
        reports = data.get("reports_markdown", {})
        if report_name not in reports:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown report `{report_name}`. Available: {list(reports.keys())}",
            )
        return {"report_name": report_name, "markdown": reports[report_name]}

    @app.post("/api/audit/csv")
    async def audit_uploaded_csv(
        file: UploadFile = File(...),
        alpha: float = 0.10,
        confidence_floor: float = 0.55,
    ) -> dict[str, Any]:
        """Run universal SR 11-7 calibration, conformal, slice, and drift audit on any uploaded CSV."""
        import io

        from modelguard.validation.byo_audit import audit_predictions_dataframe

        raw_bytes = await file.read()
        try:
            df_in = pd.read_csv(io.BytesIO(raw_bytes))
            return audit_predictions_dataframe(
                df=df_in,
                dataset_name=file.filename or "uploaded_predictions.csv",
                alpha=alpha,
                confidence_floor=confidence_floor,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Serve compiled React frontend when present (e.g. production Docker container)
    frontend_dist = Path(os.getenv("MODELGUARD_FRONTEND_DIST", "frontend/dist"))
    if frontend_dist.exists():
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    return app


app = create_app()
