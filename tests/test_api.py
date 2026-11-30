"""End-to-end offline pipeline + FastAPI integration tests using deterministic fixtures."""

from __future__ import annotations

from pathlib import Path

import yaml
from fastapi.testclient import TestClient
from tests.conftest import build_synthetic_raw_cfpb

from modelguard.api.app import ModelGuardService, create_app
from modelguard.cli import run_full_pipeline
from modelguard.config import PipelineConfig
from modelguard.models.embeddings import HashingEmbeddingEncoder


def test_full_pipeline_and_api_endpoints(
    synthetic_pipeline_config: PipelineConfig, tmp_path: Path
) -> None:
    raw = build_synthetic_raw_cfpb(n_per_split=110, seed=42)
    raw.to_parquet(synthetic_pipeline_config.data.raw_cache_path, index=False)

    cfg_path = tmp_path / "pipeline.yaml"
    cfg_dict = synthetic_pipeline_config.model_dump(mode="json")
    cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")

    payload = run_full_pipeline(
        config_path=str(cfg_path),
        policy_path="configs/governance_thresholds.yaml",
        offline_encoder=True,
        log_mlflow=False,
    )

    assert payload["data_quality"]["passed"] is True
    assert len(payload["modeling"]["challengers"]) == 5
    assert payload["governance"]["overall_rating"] in {"GREEN", "AMBER", "RED"}
    assert (synthetic_pipeline_config.modeling.reports_dir / "validation_report.md").exists()
    assert (synthetic_pipeline_config.modeling.reports_dir / "model_card.md").exists()

    service = ModelGuardService(
        champion_dir=synthetic_pipeline_config.modeling.champion_dir,
        bundle_json_path=synthetic_pipeline_config.modeling.validation_bundle_path,
        encoder=HashingEmbeddingEncoder(dimension=64),
    )
    app = create_app(service=service)
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["live_inference_ready"] is True

    r_summary = client.get("/api/validation/summary")
    assert r_summary.status_code == 200
    assert "governance" in r_summary.json()

    r_drift = client.get("/api/monitoring/drift")
    assert r_drift.status_code == 200
    assert r_drift.json()["months_monitored"] > 0

    r_topics = client.get("/api/topics")
    assert r_topics.status_code == 200
    assert len(r_topics.json()) > 0

    r_report = client.get("/api/reports/model_card")
    assert r_report.status_code == 200
    assert "CFPB" in r_report.json()["markdown"]

    r_pred = client.post(
        "/api/predict",
        json={
            "narrative": "My mortgage servicer misapplied my escrow payment and threatened foreclosure on my home loan."
        },
    )
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert body["routing_decision"] in {"AUTO_ROUTE", "ABSTAIN_HUMAN_REVIEW"}
    assert len(body["conformal_prediction_set"]) >= 1
    assert len(body["probabilities"]) == 4
    assert body["latency_ms"] >= 0
