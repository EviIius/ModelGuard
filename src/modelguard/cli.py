"""Unified Typer CLI orchestrating ModelGuard ingestion, training, SR 11-7 validation, and serving."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import typer
from rich.console import Console

from modelguard.config import load_governance_policy, load_pipeline_config
from modelguard.data.cfpb_client import ingest_cfpb_data
from modelguard.data.contracts import validate_data_contracts
from modelguard.data.preprocess import preprocess_complaints, save_processed_splits
from modelguard.models.challengers import get_structural_matrix
from modelguard.models.embeddings import EmbeddingEncoder, FastEmbedEncoder, HashingEmbeddingEncoder
from modelguard.models.registry import (
    load_champion_bundle,
    save_champion_bundle,
    train_and_benchmark_challengers,
)
from modelguard.models.remediation import run_v2_remediation_experiment
from modelguard.monitoring.drift import run_temporal_drift_monitoring
from modelguard.topics.emerging_themes import discover_emerging_themes
from modelguard.validation.audit import run_perturbation_stress_tests, run_slice_audit
from modelguard.validation.byo_audit import audit_predictions_file
from modelguard.validation.governance import evaluate_governance_gates
from modelguard.validation.report_generator import generate_validation_artifacts

app = typer.Typer(
    name="modelguard",
    help="ModelGuard — Financial Complaint NLP & SR 11-7 Model Risk Validation Platform",
)
console = Console()


def _make_encoder(model_name: str, cache_dir: Path, offline_encoder: bool = False) -> EmbeddingEncoder:
    if offline_encoder:
        return HashingEmbeddingEncoder(dimension=64)
    return FastEmbedEncoder(model_name=model_name, cache_dir=cache_dir)


def run_full_pipeline(
    config_path: str = "configs/pipeline.yaml",
    policy_path: str = "configs/governance_thresholds.yaml",
    force_refresh: bool = False,
    offline_encoder: bool = False,
    log_mlflow: bool = True,
) -> dict[str, Any]:
    """Execute the full end-to-end ModelGuard ingestion, training, validation, drift, remediation, and reporting pipeline."""
    cfg = load_pipeline_config(config_path)
    policy = load_governance_policy(policy_path)

    console.rule("[bold cyan]Stage 1: CFPB Ingestion & Temporal Preprocessing")
    raw_df = ingest_cfpb_data(cfg.data, force_refresh=force_refresh)
    df, prep_meta = preprocess_complaints(raw_df, cfg)
    save_processed_splits(df, cfg.data.processed_dir)
    dq_report = validate_data_contracts(df)
    console.print(
        f"Retained [bold]{len(df):,}[/bold] complaints across {len(prep_meta['retained_classes'])} classes | "
        f"Contracts passed: [bold {'green' if dq_report.passed else 'red'}]{dq_report.passed}[/]"
    )
    if not dq_report.passed:
        failed = [c.name for c in dq_report.checks if not c.passed]
        raise RuntimeError(f"Data quality contracts failed: {failed}")

    console.rule("[bold cyan]Stage 2: Champion vs. Challenger Modeling, Calibration & Conformal")
    encoder = _make_encoder(
        cfg.modeling.embedding_model, cfg.modeling.embedding_cache_dir, offline_encoder=offline_encoder
    )
    bundle, model_summary = train_and_benchmark_challengers(df, cfg, encoder, log_mlflow=log_mlflow)
    save_champion_bundle(bundle, cfg.modeling.champion_dir)
    console.print(
        f"Selected Champion: [bold green]{bundle.champion_display_name}[/bold green] "
        f"(Macro-F1={model_summary['champion_macro_f1']:.4f}, "
        f"ECE={model_summary['champion_calibration']['ece_after']:.4f}, "
        f"Coverage={model_summary['champion_conformal']['empirical_coverage']:.3f})"
    )

    console.rule("[bold cyan]Stage 3: SR 11-7 Slice Disparity, Stress Audit & Drift Replay")
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    monitor_df = df[df["split"] == "monitor"].reset_index(drop=True)
    emb_test = encoder.encode(test_df["narrative_clean"].tolist(), cache_key="test")
    emb_monitor = encoder.encode(monitor_df["narrative_clean"].tolist(), cache_key="monitor")

    test_struct = get_structural_matrix(test_df)
    cal_probs_test = bundle.calibrator.transform(
        bundle.model.predict_proba(test_df["narrative_clean"].tolist(), emb_test, test_struct)
    )
    pred_sets_test = bundle.conformal.predict_sets(cal_probs_test)

    slice_audit = run_slice_audit(test_df, cal_probs_test, pred_sets_test, bundle)
    stress_test = run_perturbation_stress_tests(
        test_df,
        bundle,
        encoder,
        sample_size=cfg.modeling.stress_test_sample_size,
        seed=cfg.project.random_seed,
    )
    drift_report = run_temporal_drift_monitoring(
        test_df=test_df,
        monitor_df=monitor_df,
        emb_test=emb_test,
        emb_monitor=emb_monitor,
        bundle=bundle,
    )

    console.rule("[bold cyan]Stage 4: Emerging Themes, v1->v2 Remediation & Governance Decision")
    ordered_dfs = [
        df[df["split"] == s].reset_index(drop=True)
        for s in ("train", "calibration", "test", "monitor")
    ]
    topic_df = pd.concat(ordered_dfs, ignore_index=True)
    emb_train = encoder.encode(ordered_dfs[0]["narrative_clean"].tolist(), cache_key="train")
    emb_cal = encoder.encode(ordered_dfs[1]["narrative_clean"].tolist(), cache_key="calibration")
    import numpy as np

    emb_all = np.vstack([emb_train, emb_cal, emb_test, emb_monitor])
    topic_index, topics = discover_emerging_themes(
        topic_df, emb_all, n_topics=cfg.modeling.n_emerging_topics, seed=cfg.project.random_seed
    )
    joblib.dump(topic_index, Path(cfg.modeling.champion_dir) / "topic_index.joblib", compress=3)

    remediation = run_v2_remediation_experiment(
        df=df,
        emb_train=emb_train,
        emb_cal=emb_cal,
        emb_test=emb_test,
        emb_monitor=emb_monitor,
        v1_bundle=bundle,
        max_word=cfg.modeling.tfidf_max_features_word,
        max_char=cfg.modeling.tfidf_max_features_char,
        seed=cfg.project.random_seed,
    )
    aci = remediation["aci"]
    console.print(
        f"v2 ACI Conformal Recovery (2026 post-drift): "
        f"[yellow]{aci['post_drift_2026_v1_coverage']:.1%}[/yellow] -> "
        f"[bold green]{aci['post_drift_2026_v2_coverage']:.1%}[/bold green]"
    )
    if remediation["rolling_retrain"]["status"] == "evaluated":
        rr = remediation["rolling_retrain"]
        console.print(
            f"v2 Rolling Retrain (2026-03..05 holdout): "
            f"Macro-F1 {rr['v1_macro_f1']:.4f} -> [bold green]{rr['v2_macro_f1']:.4f}[/bold green] "
            f"({rr['macro_f1_lift']:+.4f}) | Cov {rr['v1_conformal_coverage']:.1%} -> {rr['v2_conformal_coverage']:.1%}"
        )

    cov_err = abs(
        model_summary["champion_conformal"]["empirical_coverage"]
        - model_summary["champion_conformal"]["nominal_coverage"]
    )
    gate_metrics = {
        "out_of_time_macro_f1": model_summary["champion_macro_f1"],
        "baseline_lift_macro_f1": model_summary["baseline_lift_macro_f1"],
        "expected_calibration_error": model_summary["champion_calibration"]["ece_after"],
        "conformal_coverage_error": round(cov_err, 4),
        "max_slice_f1_gap": slice_audit["max_slice_f1_gap"],
        "perturbation_flip_rate": stress_test["worst_invariance_flip_rate"],
        "max_feature_psi": drift_report["max_feature_psi"],
        "max_embedding_drift": drift_report["max_embedding_drift"],
        "rolling_f1_degradation": drift_report["max_f1_degradation"],
    }
    governance = evaluate_governance_gates(gate_metrics, policy)

    payload = {
        "project": cfg.project.model_dump(),
        "preprocessing": prep_meta,
        "data_quality": dq_report.model_dump(),
        "modeling": model_summary,
        "slice_audit": slice_audit,
        "stress_test": stress_test,
        "drift": drift_report,
        "topics": topics,
        "remediation": remediation,
        "governance": governance,
    }
    written = generate_validation_artifacts(
        bundle_payload=payload,
        reports_dir=cfg.modeling.reports_dir,
        validation_bundle_path=cfg.modeling.validation_bundle_path,
        frontend_bundle_path=cfg.modeling.frontend_bundle_path,
    )
    console.print(
        f"[bold]SR 11-7 Governance Rating:[/bold] {governance['decision']} ({governance['overall_rating']})"
    )
    for key, path in written.items():
        console.print(f"  Wrote {key}: [cyan]{path}[/cyan]")
    return payload


@app.command()
def ingest(
    config: str = typer.Option("configs/pipeline.yaml", help="Path to pipeline YAML"),
    force_refresh: bool = typer.Option(False, help="Re-download raw CFPB data ignoring cache"),
) -> None:
    """Ingest and preprocess real CFPB consumer complaints into strict temporal splits."""
    cfg = load_pipeline_config(config)
    raw_df = ingest_cfpb_data(cfg.data, force_refresh=force_refresh)
    df, _ = preprocess_complaints(raw_df, cfg)
    save_processed_splits(df, cfg.data.processed_dir)
    report = validate_data_contracts(df)
    console.print(f"Processed {len(df):,} complaints. Contracts passed: {report.passed}")


@app.command()
def train(
    config: str = typer.Option("configs/pipeline.yaml", help="Path to pipeline YAML"),
    offline_encoder: bool = typer.Option(False, help="Use offline hashing encoder instead of MiniLM"),
) -> None:
    """Train Champion & Challenger models from cached processed splits."""
    cfg = load_pipeline_config(config)
    df = pd.read_parquet(Path(cfg.data.processed_dir) / "all_processed.parquet")
    encoder = _make_encoder(
        cfg.modeling.embedding_model, cfg.modeling.embedding_cache_dir, offline_encoder=offline_encoder
    )
    bundle, summary = train_and_benchmark_challengers(df, cfg, encoder)
    save_champion_bundle(bundle, cfg.modeling.champion_dir)
    console.print(f"Saved champion `{bundle.champion_name}` (Macro-F1={summary['champion_macro_f1']})")


@app.command()
def validate(
    config: str = typer.Option("configs/pipeline.yaml", help="Path to pipeline YAML"),
    policy: str = typer.Option("configs/governance_thresholds.yaml", help="Path to governance policy"),
    offline_encoder: bool = typer.Option(False, help="Use offline hashing encoder instead of MiniLM"),
) -> None:
    """Run SR 11-7 validation audit, drift replay, and report generation on saved Champion."""
    cfg = load_pipeline_config(config)
    pol = load_governance_policy(policy)
    df = pd.read_parquet(Path(cfg.data.processed_dir) / "all_processed.parquet")
    bundle = load_champion_bundle(cfg.modeling.champion_dir)
    encoder = _make_encoder(
        cfg.modeling.embedding_model, cfg.modeling.embedding_cache_dir, offline_encoder=offline_encoder
    )
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    monitor_df = df[df["split"] == "monitor"].reset_index(drop=True)
    emb_test = encoder.encode(test_df["narrative_clean"].tolist(), cache_key="test")
    emb_mon = encoder.encode(monitor_df["narrative_clean"].tolist(), cache_key="monitor")
    probs = bundle.calibrator.transform(
        bundle.model.predict_proba(
            test_df["narrative_clean"].tolist(), emb_test, get_structural_matrix(test_df)
        )
    )
    sets = bundle.conformal.predict_sets(probs)
    slice_audit = run_slice_audit(test_df, probs, sets, bundle)
    stress = run_perturbation_stress_tests(
        test_df, bundle, encoder, sample_size=cfg.modeling.stress_test_sample_size
    )
    drift = run_temporal_drift_monitoring(test_df, monitor_df, emb_test, emb_mon, bundle)
    console.print(
        f"Slice max gap: {slice_audit['max_slice_f1_gap']} | "
        f"Stress max flip: {stress['worst_invariance_flip_rate']} | "
        f"Drift max PSI: {drift['max_feature_psi']} | Policy: {pol.policy_version}"
    )


@app.command()
def audit(
    file: str = typer.Argument(..., help="Path to predictions CSV or Parquet file"),
    target_col: str | None = typer.Option(None, help="Ground-truth target column name"),
    date_col: str | None = typer.Option(None, help="Optional timestamp column for monthly drift"),
    alpha: float = typer.Option(0.10, help="Conformal miscoverage level (default 0.10 -> 90% cov)"),
    confidence_floor: float = typer.Option(0.55, help="Abstention confidence floor"),
    policy: str = typer.Option("configs/governance_thresholds.yaml", help="SR 11-7 policy YAML"),
    output_json: str | None = typer.Option(None, help="Optional path to save audit JSON"),
) -> None:
    """Audit ANY binary or multi-class classifier's predictions CSV/Parquet against SR 11-7 controls."""
    import json

    result = audit_predictions_file(
        file_path=file,
        target_col=target_col,
        date_col=date_col,
        alpha=alpha,
        confidence_floor=confidence_floor,
        policy_path=policy,
    )
    m = result["metrics"]
    c = result["conformal"]
    g = result["governance"]
    console.rule(f"[bold cyan]ModelGuard BYO Audit — {result['dataset_name']}")
    console.print(
        f"Rows: {result['total_rows']:,} ({len(result['class_names'])} classes) | "
        f"Macro-F1: [bold]{m['macro_f1']:.4f}[/bold] | "
        f"ECE: {m['ece_before']:.4f} -> [bold green]{m['ece_after']:.4f}[/bold green] | "
        f"Conformal Cov: [bold]{c['empirical_coverage']:.1%}[/bold] (set={c['avg_set_size']:.2f})"
    )
    console.print(f"Governance Verdict: [bold]{g['decision']} ({g['overall_rating']})[/bold]")
    if output_json:
        Path(output_json).write_text(json.dumps(result, indent=2), encoding="utf-8")
        console.print(f"Saved audit JSON to [cyan]{output_json}[/cyan]")


@app.command()
def pipeline(
    config: str = typer.Option("configs/pipeline.yaml", help="Path to pipeline YAML"),
    policy: str = typer.Option("configs/governance_thresholds.yaml", help="Path to governance policy"),
    force_refresh: bool = typer.Option(False, help="Re-download raw CFPB data"),
    offline_encoder: bool = typer.Option(False, help="Use offline hashing encoder instead of MiniLM"),
) -> None:
    """Run the full end-to-end ModelGuard pipeline (ingest -> train -> audit -> drift -> remediation -> reports)."""
    run_full_pipeline(
        config_path=config,
        policy_path=policy,
        force_refresh=force_refresh,
        offline_encoder=offline_encoder,
    )
