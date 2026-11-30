"""Tests for Adaptive Conformal Inference (ACI) remediation and universal BYO-CSV auditing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from scipy.special import softmax

from modelguard.api.app import ModelGuardService, create_app
from modelguard.models.remediation import run_adaptive_conformal_replay
from modelguard.validation.byo_audit import audit_predictions_dataframe, audit_predictions_file


def test_aci_recovers_coverage_under_distribution_shift() -> None:
    rng = np.random.default_rng(17)
    # Initial clean calibration cohort
    cal_logits = rng.normal(0, 2.2, size=(300, 4))
    cal_probs = softmax(cal_logits, axis=1)
    cal_true = np.array([rng.choice(4, p=p) for p in cal_probs])

    # Monitoring cohort with genuine concept/accuracy shift starting in month 4
    rows = []
    probs_list = []
    y_list = []
    for m in range(1, 9):
        ym = f"2026-{m:02d}"
        logits = rng.normal(0, 2.2, size=(120, 4))
        pred_p = softmax(logits * 2.0, axis=1)
        if m < 4:
            y = np.array([rng.choice(4, p=p) for p in softmax(logits, axis=1)])
        else:
            # Post-shift: noisier true labels breaking static exchangeability
            shifted_p = softmax(logits * 0.45, axis=1)
            y = np.array([rng.choice(4, p=p) for p in shifted_p])
        for _ in range(120):
            rows.append({"year_month": ym})
        probs_list.append(pred_p)
        y_list.append(y)

    mon_df = pd.DataFrame(rows)
    res = run_adaptive_conformal_replay(
        monitor_df=mon_df,
        mon_probs=np.vstack(probs_list),
        mon_true=np.concatenate(y_list),
        cal_probs_init=cal_probs,
        cal_true_init=cal_true,
        alpha=0.10,
        gamma=0.15,
        window_size=240,
    )
    # ACI should substantially recover coverage relative to static conformal after shift
    assert res["overall_v2_aci_coverage"] > res["overall_v1_static_coverage"] + 0.08


def test_byo_audit_binary_and_multiclass_csv(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n = 240
    logits = rng.normal(0, 1.8, size=(n, 3))
    probs = softmax(logits, axis=1)
    classes = ["Billing", "Fraud", "Technical"]
    y = [classes[rng.choice(3, p=p)] for p in probs]
    df_multi = pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
            "y_true": y,
            "prob_Billing": probs[:, 0],
            "prob_Fraud": probs[:, 1],
            "prob_Technical": probs[:, 2],
            "region": rng.choice(["North", "South", "West"], size=n),
        }
    )
    csv_path = tmp_path / "support_preds.csv"
    df_multi.to_csv(csv_path, index=False)

    res = audit_predictions_file(csv_path)
    assert res["total_rows"] == n
    assert len(res["class_names"]) == 3
    assert res["drift"]["has_dates"] is True
    assert len(res["slice_audit"]["slices"]) >= 2
    assert res["governance"]["overall_rating"] in {"GREEN", "AMBER", "RED"}

    # Binary single-prob CSV
    p1 = np.clip(rng.beta(2, 5, size=180), 0.02, 0.98)
    y_bin = (rng.random(180) < p1).astype(int)
    df_bin = pd.DataFrame(
        {
            "y_true": y_bin,
            "prob": p1,
            "segment": rng.choice(["Retail", "SMB"], size=180),
        }
    )
    res_bin = audit_predictions_dataframe(df_bin, dataset_name="fraud_binary.csv")
    assert len(res_bin["class_names"]) == 2
    assert res_bin["conformal"]["empirical_coverage"] >= 0.75

    # FastAPI multipart CSV upload endpoint
    app = create_app(service=ModelGuardService(champion_dir=tmp_path, bundle_json_path=tmp_path / "x.json"))
    client = TestClient(app)
    with csv_path.open("rb") as fh:
        resp = client.post("/api/audit/csv", files={"file": ("support_preds.csv", fh, "text/csv")})
    assert resp.status_code == 200
    assert resp.json()["dataset_name"] == "support_preds.csv"
