"""Typed YAML configuration loaders for ModelGuard pipeline and SR 11-7 governance policy."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class ProjectConfig(BaseModel):
    name: str = "ModelGuard"
    version: str = "0.1.0"
    random_seed: int = 42


class DataConfig(BaseModel):
    source: Literal["cfpb_hf_parquet", "cfpb_api", "local_parquet"] = "cfpb_hf_parquet"
    hf_dataset: str = "Mouwiya/cfpb-consumer-complaints"
    hf_shard_stride: int = 2
    api_url: str = "https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/"
    raw_cache_path: Path = Path("data/raw/cfpb_complaints.parquet")
    processed_dir: Path = Path("data/processed")
    start_month: str = "2023-01"
    end_month: str = "2026-06"
    samples_per_month: int = 350
    min_narrative_chars: int = 40
    min_class_samples: int = 120
    product_mapping: dict[str, str] = Field(default_factory=dict)


class SplitsConfig(BaseModel):
    train_start: str = "2023-01-01"
    train_end: str = "2024-06-30"
    calibration_start: str = "2024-07-01"
    calibration_end: str = "2024-12-31"
    test_start: str = "2025-01-01"
    test_end: str = "2025-06-30"
    monitor_start: str = "2025-07-01"
    monitor_end: str = "2026-10-31"


class ModelingConfig(BaseModel):
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_cache_dir: Path = Path("artifacts/embeddings")
    tfidf_max_features_word: int = 25000
    tfidf_max_features_char: int = 15000
    conformal_alpha: float = 0.10
    abstention_confidence_floor: float = 0.55
    ood_distance_percentile: float = 99.0
    mlflow_tracking_uri: str = "file:./artifacts/mlruns"
    mlflow_experiment_name: str = "modelguard-cfpb-nlp"
    champion_dir: Path = Path("artifacts/champion")
    validation_bundle_path: Path = Path("artifacts/validation_bundle.json")
    frontend_bundle_path: Path = Path("frontend/public/validation_bundle.json")
    reports_dir: Path = Path("reports")
    stress_test_sample_size: int = 400
    llm_audit_sample_size: int = 100
    n_emerging_topics: int = 10


class PipelineConfig(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    splits: SplitsConfig = Field(default_factory=SplitsConfig)
    modeling: ModelingConfig = Field(default_factory=ModelingConfig)


class GateRule(BaseModel):
    description: str
    direction: Literal["higher_is_better", "lower_is_better"]
    green_min: float | None = None
    amber_min: float | None = None
    green_max: float | None = None
    amber_max: float | None = None
    remediation: str


class GovernancePolicy(BaseModel):
    policy_version: str = "1.0.0"
    framework: str = "SR 11-7 / Internal MRM NLP Validation Standard"
    gates: dict[str, GateRule]


def load_pipeline_config(path: str | Path = "configs/pipeline.yaml") -> PipelineConfig:
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return PipelineConfig.model_validate(raw)


def load_governance_policy(
    path: str | Path = "configs/governance_thresholds.yaml",
) -> GovernancePolicy:
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return GovernancePolicy.model_validate(raw)
