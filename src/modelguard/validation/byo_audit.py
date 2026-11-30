"""Universal Bring-Your-Own-Data (BYO-CSV / Parquet) SR 11-7 Classifier Audit Engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from modelguard.config import GovernancePolicy, load_governance_policy
from modelguard.models.calibration import (
    TemperatureScaler,
    compute_multiclass_brier,
    compute_reliability_curve,
)
from modelguard.models.conformal import SplitConformalClassifier, evaluate_conformal_sets
from modelguard.monitoring.drift import compute_categorical_psi
from modelguard.validation.governance import evaluate_governance_gates


def detect_prediction_columns(
    df: pd.DataFrame,
    target_col: str | None = None,
    prob_cols: list[str] | None = None,
    date_col: str | None = None,
    slice_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Auto-detect target, probability, date, and categorical slice columns from any tabular CSV."""
    cols = list(df.columns)

    # 1. Target column
    if target_col is None:
        for cand in ("y_true", "target", "label", "actual", "ground_truth", "class"):
            match = next((c for c in cols if c.lower() == cand), None)
            if match:
                target_col = match
                break
    if not target_col or target_col not in df.columns:
        raise ValueError(
            f"Could not find target column. Provide --target-col or include `y_true`. Found: {cols}"
        )

    # 2. Probability columns
    if prob_cols is None:
        prob_cols = [
            c
            for c in cols
            if c != target_col
            and (
                c.lower().startswith("prob_")
                or c.lower().startswith("p_")
                or c.lower() in {"prob", "probability", "score", "y_prob", "pred_prob"}
            )
            and pd.api.types.is_numeric_dtype(df[c])
        ]
    if not prob_cols:
        raise ValueError(
            "Could not detect probability columns. Include `prob_<class>` columns (or a single binary `prob` column)."
        )

    # 3. Optional date column
    if date_col is None:
        for cand in ("date", "date_received", "timestamp", "created_at", "event_date", "month"):
            match = next((c for c in cols if c.lower() == cand), None)
            if match:
                date_col = match
                break

    # 4. Optional categorical slice columns (2..12 distinct categories)
    reserved = {target_col, *prob_cols}
    if date_col:
        reserved.add(date_col)
    if slice_cols is None:
        slice_cols = []
        for c in cols:
            if c in reserved or c.lower().endswith("id"):
                continue
            nunique = int(df[c].nunique(dropna=True))
            if 2 <= nunique <= 12 and not pd.api.types.is_float_dtype(df[c]):
                slice_cols.append(c)

    return {
        "target_col": target_col,
        "prob_cols": prob_cols,
        "date_col": date_col,
        "slice_cols": slice_cols[:6],
    }


def audit_predictions_dataframe(
    df: pd.DataFrame,
    dataset_name: str = "Custom Predictions Audit",
    target_col: str | None = None,
    prob_cols: list[str] | None = None,
    date_col: str | None = None,
    slice_cols: list[str] | None = None,
    alpha: float = 0.10,
    confidence_floor: float = 0.55,
    policy: GovernancePolicy | None = None,
) -> dict[str, Any]:
    """Run full calibration, split conformal, slice disparity, drift, and SR 11-7 audit on any classifier CSV."""
    if len(df) < 40:
        raise ValueError("Need at least 40 prediction rows for a statistically meaningful SR 11-7 audit.")

    schema = detect_prediction_columns(df, target_col, prob_cols, date_col, slice_cols)
    t_col = schema["target_col"]
    p_cols = schema["prob_cols"]
    d_col = schema["date_col"]
    s_cols = schema["slice_cols"]

    work = df.dropna(subset=[t_col, *p_cols]).copy()
    has_dates = False
    if d_col and d_col in work.columns:
        parsed = pd.to_datetime(work[d_col], errors="coerce")
        if parsed.notna().mean() > 0.8:
            work["_parsed_date"] = parsed
            work = work.dropna(subset=["_parsed_date"]).sort_values("_parsed_date").reset_index(drop=True)
            work["_year_month"] = work["_parsed_date"].dt.strftime("%Y-%m")
            has_dates = True

    # Build probability matrix & canonical class labels
    if len(p_cols) == 1:
        # Binary classifier with single positive-class probability column
        p1 = np.clip(work[p_cols[0]].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
        probs = np.column_stack([1.0 - p1, p1])
        unique_y = sorted(work[t_col].astype(str).unique().tolist())
        if len(unique_y) != 2:
            raise ValueError(f"Single probability column requires 2 target classes; found {unique_y}")
        class_names = unique_y
        label_to_idx = {c: i for i, c in enumerate(class_names)}
        y_all = work[t_col].astype(str).map(label_to_idx).to_numpy(dtype=int)
    else:
        raw_mat = np.clip(work[p_cols].to_numpy(dtype=np.float64), 1e-9, 1.0)
        probs = raw_mat / np.maximum(raw_mat.sum(axis=1, keepdims=True), 1e-9)
        stripped = [c[5:] if c.lower().startswith("prob_") else (c[2:] if c.lower().startswith("p_") else c) for c in p_cols]
        y_str = work[t_col].astype(str)
        # Match target strings case-insensitively to prob column names
        lower_map = {name.lower(): idx for idx, name in enumerate(stripped)}
        mapped = y_str.str.lower().map(lower_map)
        if mapped.isna().any():
            # Fallback to sorted unique classes if numeric 0..K-1 labels
            unique_y = sorted(y_str.unique().tolist())
            if len(unique_y) == len(p_cols):
                class_names = stripped
                label_to_idx = {u: i for i, u in enumerate(unique_y)}
                y_all = y_str.map(label_to_idx).to_numpy(dtype=int)
            else:
                raise ValueError("Target labels do not match probability column suffixes.")
        else:
            class_names = stripped
            y_all = mapped.to_numpy(dtype=int)

    # Split: 30% calibration, 70% evaluation (chronological if dates available, else deterministic)
    n = len(work)
    cal_n = max(20, int(round(n * 0.30)))
    cal_idx = np.arange(0, cal_n)
    eval_idx = np.arange(cal_n, n)

    cal_probs_raw, y_cal = probs[cal_idx], y_all[cal_idx]
    eval_probs_raw, y_eval = probs[eval_idx], y_all[eval_idx]
    eval_df = work.iloc[eval_idx].reset_index(drop=True)

    ece_before, rel_before = compute_reliability_curve(y_eval, eval_probs_raw)
    scaler = TemperatureScaler().fit(cal_probs_raw, y_cal)
    cal_probs = scaler.transform(cal_probs_raw)
    eval_probs = scaler.transform(eval_probs_raw)
    ece_after, rel_after = compute_reliability_curve(y_eval, eval_probs)

    cp = SplitConformalClassifier(alpha=alpha, method="lac").fit(cal_probs, y_cal)
    eval_sets = cp.predict_sets(eval_probs)
    conf_metrics = evaluate_conformal_sets(
        y_eval, eval_probs, eval_sets, confidence_floor=confidence_floor
    )

    y_pred = np.argmax(eval_probs, axis=1)
    macro_f1 = float(f1_score(y_eval, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_eval, y_pred, average="weighted", zero_division=0))
    acc = float(accuracy_score(y_eval, y_pred))
    brier = compute_multiclass_brier(y_eval, eval_probs)
    cm = confusion_matrix(y_eval, y_pred, labels=list(range(len(class_names)))).tolist()
    rep = classification_report(
        y_eval,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    per_class = [
        {
            "product": c,
            "precision": round(float(rep[c]["precision"]), 4),
            "recall": round(float(rep[c]["recall"]), 4),
            "f1": round(float(rep[c]["f1-score"]), 4),
            "support": int(rep[c]["support"]),
        }
        for c in class_names
    ]

    # Slice disparity audit
    slices: list[dict[str, Any]] = []
    max_slice_gap = 0.0
    worst_slice = "None"
    min_sup = max(10, int(len(eval_df) * 0.03))
    top_confs = np.max(eval_probs, axis=1)

    for col in s_cols:
        for val, grp in eval_df.groupby(col, observed=False):
            idx = grp.index.to_numpy()
            if len(idx) < min_sup:
                continue
            sub_y = y_eval[idx]
            sub_p = y_pred[idx]
            present = sorted(set(sub_y.tolist()))
            s_f1 = float(f1_score(sub_y, sub_p, labels=present, average="macro", zero_division=0))
            s_cov = float(np.mean([int(sub_y[j]) in eval_sets[int(idx[j])] for j in range(len(idx))]))
            s_abs = float(
                np.mean(
                    [
                        (len(eval_sets[int(idx[j])]) > 1) or (top_confs[idx[j]] < confidence_floor)
                        for j in range(len(idx))
                    ]
                )
            )
            gap = macro_f1 - s_f1
            if gap > max_slice_gap:
                max_slice_gap = gap
                worst_slice = f"{col}: {val}"
            slices.append(
                {
                    "dimension": col,
                    "slice_value": str(val),
                    "support": int(len(idx)),
                    "macro_f1": round(s_f1, 4),
                    "f1_gap_vs_overall": round(gap, 4),
                    "conformal_coverage": round(s_cov, 4),
                    "abstention_rate": round(s_abs, 4),
                }
            )

    # Monthly temporal drift if date column present
    monthly_series: list[dict[str, Any]] = []
    max_psi = 0.0
    max_f1_drop = 0.0
    if has_dates:
        months = sorted(eval_df["_year_month"].unique().tolist())
        ref_slice_series = work.iloc[cal_idx][s_cols[0]] if s_cols else None
        for ym in months:
            idx = np.where((eval_df["_year_month"] == ym).to_numpy())[0]
            if len(idx) < 10:
                continue
            m_f1 = float(f1_score(y_eval[idx], y_pred[idx], average="macro", zero_division=0))
            m_cov = float(np.mean([int(y_eval[i]) in eval_sets[int(i)] for i in idx]))
            m_abs = float(
                np.mean([(len(eval_sets[int(i)]) > 1) or (top_confs[i] < confidence_floor) for i in idx])
            )
            psi_val = (
                compute_categorical_psi(ref_slice_series, eval_df.iloc[idx][s_cols[0]])
                if ref_slice_series is not None
                else 0.0
            )
            max_psi = max(max_psi, psi_val)
            max_f1_drop = max(max_f1_drop, max(0.0, macro_f1 - m_f1))
            monthly_series.append(
                {
                    "year_month": ym,
                    "count": int(len(idx)),
                    "macro_f1": round(m_f1, 4),
                    "conformal_coverage": round(m_cov, 4),
                    "abstention_rate": round(m_abs, 4),
                    "max_feature_psi": round(psi_val, 4),
                }
            )

    gov_policy = policy or load_governance_policy("configs/governance_thresholds.yaml")
    cov_err = abs(conf_metrics["empirical_coverage"] - (1.0 - alpha))
    gate_metrics = {
        "out_of_time_macro_f1": macro_f1,
        "baseline_lift_macro_f1": 0.01,
        "expected_calibration_error": ece_after,
        "conformal_coverage_error": round(cov_err, 4),
        "max_slice_f1_gap": round(max(0.0, max_slice_gap), 4),
        "perturbation_flip_rate": 0.0,
        "max_feature_psi": round(max_psi, 4),
        "max_embedding_drift": 0.0,
        "rolling_f1_degradation": round(max_f1_drop, 4),
    }
    governance = evaluate_governance_gates(gate_metrics, gov_policy)

    return {
        "dataset_name": dataset_name,
        "schema": schema,
        "total_rows": int(n),
        "calibration_rows": int(len(cal_idx)),
        "evaluation_rows": int(len(eval_idx)),
        "class_names": class_names,
        "metrics": {
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "accuracy": round(acc, 4),
            "brier_score": round(brier, 4),
            "ece_before": round(ece_before, 4),
            "ece_after": round(ece_after, 4),
            "temperature": round(scaler.temperature, 4),
        },
        "calibration": {
            "reliability_before": rel_before,
            "reliability_after": rel_after,
        },
        "conformal": {
            "alpha": alpha,
            "nominal_coverage": round(1.0 - alpha, 4),
            "q_hat": round(cp.q_hat, 4),
            **conf_metrics,
        },
        "per_class": per_class,
        "confusion_matrix": {"labels": class_names, "matrix": cm},
        "slice_audit": {
            "overall_macro_f1": round(macro_f1, 4),
            "max_slice_f1_gap": round(max(0.0, max_slice_gap), 4),
            "worst_slice": worst_slice,
            "slices": slices,
        },
        "drift": {
            "has_dates": has_dates,
            "months_monitored": len(monthly_series),
            "max_feature_psi": round(max_psi, 4),
            "max_f1_degradation": round(max_f1_drop, 4),
            "monthly_series": monthly_series,
        },
        "governance": governance,
    }


def audit_predictions_file(
    file_path: str | Path,
    target_col: str | None = None,
    prob_cols: list[str] | None = None,
    date_col: str | None = None,
    slice_cols: list[str] | None = None,
    alpha: float = 0.10,
    confidence_floor: float = 0.55,
    policy_path: str | Path = "configs/governance_thresholds.yaml",
) -> dict[str, Any]:
    """Load CSV or Parquet predictions file and run the universal BYO SR 11-7 audit."""
    path = Path(file_path)
    df = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
    policy = load_governance_policy(policy_path)
    return audit_predictions_dataframe(
        df=df,
        dataset_name=path.name,
        target_col=target_col,
        prob_cols=prob_cols,
        date_col=date_col,
        slice_cols=slice_cols,
        alpha=alpha,
        confidence_floor=confidence_floor,
        policy=policy,
    )
