"""Training orchestrator, Champion vs. Challenger benchmark, MLflow logging, and artifact registry."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from rich.console import Console
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from modelguard.config import PipelineConfig
from modelguard.models.calibration import (
    TemperatureScaler,
    compute_multiclass_brier,
    compute_nll,
    compute_reliability_curve,
)
from modelguard.models.challengers import (
    BaseComplaintModel,
    EmbeddingLightGBMModel,
    EmbeddingLogRegModel,
    HybridLexicalSemanticModel,
    TfidfLinearSVCModel,
    TfidfLogRegModel,
    get_structural_matrix,
)
from modelguard.models.conformal import SplitConformalClassifier, evaluate_conformal_sets
from modelguard.models.embeddings import EmbeddingEncoder
from modelguard.models.llm_zeroshot import run_optional_llm_benchmark

console = Console()


@dataclass
class TrainedChampionBundle:
    champion_name: str
    champion_display_name: str
    class_names: list[str]
    model: BaseComplaintModel
    calibrator: TemperatureScaler
    conformal: SplitConformalClassifier
    embedding_model_name: str
    conformal_alpha: float
    confidence_floor: float
    ood_centroids: np.ndarray
    ood_threshold: float
    ood_calibration_distances: np.ndarray


def _benchmark_latency_ms(
    model: BaseComplaintModel,
    texts: list[str],
    embeddings: np.ndarray | None,
    structural: np.ndarray | None,
    n_docs: int = 120,
) -> tuple[float, float]:
    """Measure single-document P50 and P95 inference latency (ms)."""
    n = min(n_docs, len(texts))
    latencies: list[float] = []
    for i in range(n):
        t_i = [texts[i]]
        e_i = embeddings[i : i + 1] if embeddings is not None else None
        s_i = structural[i : i + 1] if structural is not None else None
        t0 = time.perf_counter()
        model.predict_proba(t_i, e_i, s_i)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return float(np.percentile(latencies, 50)), float(np.percentile(latencies, 95))


def _top_k_accuracy(y_true: np.ndarray, probs: np.ndarray, k: int = 2) -> float:
    top_k = np.argsort(-probs, axis=1)[:, :k]
    hits = [int(y_true[i]) in top_k[i] for i in range(len(y_true))]
    return float(np.mean(hits))


def _fit_ood_detector(
    train_embeddings: np.ndarray,
    y_train: np.ndarray,
    cal_embeddings: np.ndarray,
    n_classes: int,
    percentile: float = 99.0,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Fit L2-normalized class centroids and compute 99th-percentile OOD cosine distance threshold."""
    centroids = np.zeros((n_classes, train_embeddings.shape[1]), dtype=np.float32)
    for c in range(n_classes):
        mask = y_train == c
        if mask.any():
            vec = train_embeddings[mask].mean(axis=0)
            norm = float(np.linalg.norm(vec))
            centroids[c] = vec / max(norm, 1e-8)

    # Minimum cosine distance to nearest class centroid on held-out calibration split
    sims = cal_embeddings @ centroids.T
    min_dists = 1.0 - np.max(sims, axis=1)
    threshold = float(np.percentile(min_dists, percentile))
    return centroids, threshold, min_dists


def train_and_benchmark_challengers(
    df: pd.DataFrame,
    cfg: PipelineConfig,
    encoder: EmbeddingEncoder,
    log_mlflow: bool = True,
) -> tuple[TrainedChampionBundle, dict[str, Any]]:
    """Train all challengers on train, calibrate on calibration, benchmark on out-of-time test."""
    class_names = sorted(df["target_product"].unique().tolist())
    label_to_idx = {c: i for i, c in enumerate(class_names)}

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    cal_df = df[df["split"] == "calibration"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    y_train = train_df["target_product"].map(label_to_idx).to_numpy(dtype=int)
    y_cal = cal_df["target_product"].map(label_to_idx).to_numpy(dtype=int)
    y_test = test_df["target_product"].map(label_to_idx).to_numpy(dtype=int)

    texts_train = train_df["narrative_clean"].tolist()
    texts_cal = cal_df["narrative_clean"].tolist()
    texts_test = test_df["narrative_clean"].tolist()

    struct_train = get_structural_matrix(train_df)
    struct_cal = get_structural_matrix(cal_df)
    struct_test = get_structural_matrix(test_df)

    console.print(f"Encoding dense embeddings ({encoder.model_name}) for train/cal/test...")
    emb_train = encoder.encode(texts_train, cache_key="train")
    emb_cal = encoder.encode(texts_cal, cache_key="calibration")
    emb_test = encoder.encode(texts_test, cache_key="test")

    seed = cfg.project.random_seed
    tfidf_logreg = TfidfLogRegModel(
        max_word=cfg.modeling.tfidf_max_features_word,
        max_char=cfg.modeling.tfidf_max_features_char,
        seed=seed,
    )
    tfidf_svc = TfidfLinearSVCModel(
        max_word=cfg.modeling.tfidf_max_features_word,
        max_char=cfg.modeling.tfidf_max_features_char,
        seed=seed,
    )
    bge_logreg = EmbeddingLogRegModel(seed=seed)
    bge_lgbm = EmbeddingLightGBMModel(seed=seed)

    base_models: list[BaseComplaintModel] = [tfidf_logreg, tfidf_svc, bge_logreg, bge_lgbm]

    if log_mlflow:
        import os

        tracking_uri = cfg.modeling.mlflow_tracking_uri
        if tracking_uri.startswith("sqlite:///"):
            db_path = Path(tracking_uri.removeprefix("sqlite:///")).resolve()
            db_path.parent.mkdir(parents=True, exist_ok=True)
            tracking_uri = f"sqlite:///{db_path}"
        elif tracking_uri.startswith("file:"):
            os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
            raw_path = tracking_uri.removeprefix("file://").removeprefix("file:")
            resolved = Path(raw_path).resolve()
            resolved.mkdir(parents=True, exist_ok=True)
            tracking_uri = resolved.as_uri()
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(cfg.modeling.mlflow_experiment_name)

    trained_artifacts: dict[str, dict[str, Any]] = {}
    benchmark_rows: list[dict[str, Any]] = []

    def _fit_and_eval(model: BaseComplaintModel, already_fitted: bool = False) -> None:
        t0 = time.perf_counter()
        if not already_fitted:
            model.fit(texts_train, y_train, embeddings=emb_train, structural=struct_train)
        train_seconds = time.perf_counter() - t0

        raw_probs_cal = model.predict_proba(texts_cal, emb_cal, struct_cal)
        raw_probs_test = model.predict_proba(texts_test, emb_test, struct_test)

        ece_before, rel_before = compute_reliability_curve(y_test, raw_probs_test)
        calibrator = TemperatureScaler().fit(raw_probs_cal, y_cal)
        cal_probs_cal = calibrator.transform(raw_probs_cal)
        cal_probs_test = calibrator.transform(raw_probs_test)
        ece_after, rel_after = compute_reliability_curve(y_test, cal_probs_test)

        conformal = SplitConformalClassifier(alpha=cfg.modeling.conformal_alpha, method="lac").fit(
            cal_probs_cal, y_cal
        )
        pred_sets_test = conformal.predict_sets(cal_probs_test)
        conf_metrics = evaluate_conformal_sets(
            y_test,
            cal_probs_test,
            pred_sets_test,
            confidence_floor=cfg.modeling.abstention_confidence_floor,
        )

        y_pred = np.argmax(cal_probs_test, axis=1)
        macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
        weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))
        acc = float(accuracy_score(y_test, y_pred))
        top2 = _top_k_accuracy(y_test, cal_probs_test, k=2)
        brier = compute_multiclass_brier(y_test, cal_probs_test)
        nll = compute_nll(y_test, cal_probs_test)
        p50_ms, p95_ms = _benchmark_latency_ms(model, texts_test, emb_test, struct_test)

        per_class = classification_report(
            y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0
        )
        per_class_rows = [
            {
                "product": cname,
                "precision": round(float(per_class[cname]["precision"]), 4),
                "recall": round(float(per_class[cname]["recall"]), 4),
                "f1": round(float(per_class[cname]["f1-score"]), 4),
                "support": int(per_class[cname]["support"]),
            }
            for cname in class_names
        ]
        cm = confusion_matrix(y_test, y_pred).tolist()

        # Rough CPU compute cost per 1k docs (~$0.0005-$0.003 on commodity cloud vCPU)
        cost_1k = 0.0005 if not model.uses_embeddings else 0.0030

        row = {
            "name": model.name,
            "display_name": model.display_name,
            "family": model.family,
            "status": "evaluated",
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "accuracy": round(acc, 4),
            "top2_accuracy": round(top2, 4),
            "ece_before": round(ece_before, 4),
            "ece_after": round(ece_after, 4),
            "brier_score": round(brier, 4),
            "nll": round(nll, 4),
            "temperature": round(calibrator.temperature, 4),
            "conformal_coverage": conf_metrics["empirical_coverage"],
            "conformal_avg_set_size": conf_metrics["avg_set_size"],
            "abstention_rate": conf_metrics["abstention_rate"],
            "auto_routed_accuracy": conf_metrics["auto_routed_accuracy"],
            "latency_p50_ms": round(p50_ms, 2),
            "latency_p95_ms": round(p95_ms, 2),
            "train_seconds": round(train_seconds, 2),
            "estimated_cost_per_1k_usd": cost_1k,
            "supports_exact_token_attribution": model.supports_exact_token_attribution,
        }
        benchmark_rows.append(row)

        trained_artifacts[model.name] = {
            "model": model,
            "calibrator": calibrator,
            "conformal": conformal,
            "metrics": row,
            "per_class": per_class_rows,
            "confusion_matrix": cm,
            "reliability_before": rel_before,
            "reliability_after": rel_after,
            "conformal_summary": conf_metrics,
            "cal_probs_test": cal_probs_test,
        }

        if log_mlflow:
            with mlflow.start_run(run_name=model.name):
                mlflow.log_params(
                    {
                        "model_name": model.name,
                        "family": model.family,
                        "embedding_model": encoder.model_name if model.uses_embeddings else "none",
                        "conformal_alpha": cfg.modeling.conformal_alpha,
                        "train_rows": len(train_df),
                        "cal_rows": len(cal_df),
                        "test_rows": len(test_df),
                    }
                )
                mlflow.log_metrics(
                    {
                        "test_macro_f1": macro_f1,
                        "test_weighted_f1": weighted_f1,
                        "test_accuracy": acc,
                        "test_ece_before": ece_before,
                        "test_ece_after": ece_after,
                        "test_brier": brier,
                        "conformal_coverage": conf_metrics["empirical_coverage"],
                        "conformal_avg_set_size": conf_metrics["avg_set_size"],
                        "latency_p50_ms": p50_ms,
                    }
                )

        console.print(
            f"  [cyan]{model.name:16s}[/cyan] Macro-F1={macro_f1:.4f} | "
            f"ECE={ece_before:.4f}->{ece_after:.4f} | "
            f"Cov={conf_metrics['empirical_coverage']:.3f} (set={conf_metrics['avg_set_size']:.2f}) | "
            f"P50={p50_ms:.1f}ms"
        )

    for m in base_models:
        _fit_and_eval(m)

    # Challenger 4: Hybrid Lexical + Semantic Fusion (weight tuned strictly on calibration split)
    hybrid = HybridLexicalSemanticModel(tfidf_svc, bge_logreg)
    best_w = hybrid.tune_blend_weight(texts_cal, emb_cal, y_cal)
    console.print(f"  [magenta]Hybrid fusion lexical weight tuned on calibration split: {best_w:.3f}[/magenta]")
    _fit_and_eval(hybrid, already_fitted=True)

    # Optional LLM zero-shot challenger
    llm_row = run_optional_llm_benchmark(
        texts_test, y_test, class_names, sample_size=cfg.modeling.llm_audit_sample_size, seed=seed
    )

    # Champion selection: highest out-of-time Macro-F1 (tie-break by lower ECE)
    ranked = sorted(
        benchmark_rows,
        key=lambda r: (r["macro_f1"], -r["ece_after"]),
        reverse=True,
    )
    champion_name = ranked[0]["name"]
    champ = trained_artifacts[champion_name]

    ood_centroids, ood_threshold, ood_cal_dists = _fit_ood_detector(
        emb_train, y_train, emb_cal, n_classes=len(class_names), percentile=cfg.modeling.ood_distance_percentile
    )

    bundle = TrainedChampionBundle(
        champion_name=champion_name,
        champion_display_name=champ["model"].display_name,
        class_names=class_names,
        model=champ["model"],
        calibrator=champ["calibrator"],
        conformal=champ["conformal"],
        embedding_model_name=encoder.model_name,
        conformal_alpha=cfg.modeling.conformal_alpha,
        confidence_floor=cfg.modeling.abstention_confidence_floor,
        ood_centroids=ood_centroids,
        ood_threshold=ood_threshold,
        ood_calibration_distances=ood_cal_dists,
    )

    baseline_f1 = next(r["macro_f1"] for r in benchmark_rows if r["name"] == "tfidf_logreg")
    summary = {
        "champion_name": champion_name,
        "champion_display_name": champ["model"].display_name,
        "baseline_macro_f1": baseline_f1,
        "champion_macro_f1": champ["metrics"]["macro_f1"],
        "baseline_lift_macro_f1": round(champ["metrics"]["macro_f1"] - baseline_f1, 4),
        "challengers": ranked,
        "optional_llm_challenger": llm_row,
        "champion_per_class": champ["per_class"],
        "champion_confusion_matrix": {
            "labels": class_names,
            "matrix": champ["confusion_matrix"],
        },
        "champion_calibration": {
            "temperature": champ["metrics"]["temperature"],
            "ece_before": champ["metrics"]["ece_before"],
            "ece_after": champ["metrics"]["ece_after"],
            "brier_score": champ["metrics"]["brier_score"],
            "reliability_before": champ["reliability_before"],
            "reliability_after": champ["reliability_after"],
        },
        "champion_conformal": {
            "alpha": cfg.modeling.conformal_alpha,
            "nominal_coverage": round(1.0 - cfg.modeling.conformal_alpha, 4),
            "q_hat": round(champ["conformal"].q_hat, 4),
            "confidence_floor": cfg.modeling.abstention_confidence_floor,
            **champ["conformal_summary"],
        },
        "ood_threshold": round(ood_threshold, 4),
    }
    return bundle, summary


def save_champion_bundle(bundle: TrainedChampionBundle, champion_dir: str | Path) -> Path:
    out = Path(champion_dir)
    out.mkdir(parents=True, exist_ok=True)
    bundle_path = out / "champion_bundle.joblib"
    joblib.dump(bundle, bundle_path, compress=3)
    meta = {
        "champion_name": bundle.champion_name,
        "champion_display_name": bundle.champion_display_name,
        "class_names": bundle.class_names,
        "embedding_model_name": bundle.embedding_model_name,
        "conformal_alpha": bundle.conformal_alpha,
        "confidence_floor": bundle.confidence_floor,
        "ood_threshold": round(bundle.ood_threshold, 4),
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return bundle_path


def load_champion_bundle(champion_dir: str | Path) -> TrainedChampionBundle:
    bundle_path = Path(champion_dir) / "champion_bundle.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(f"Champion bundle not found at {bundle_path}. Run `modelguard pipeline` first.")
    return joblib.load(bundle_path)
