"""Tests for CFPB preprocessing, taxonomy mapping, and zero-leakage temporal contracts."""

from __future__ import annotations

import pandas as pd

from modelguard.config import PipelineConfig
from modelguard.data.contracts import validate_data_contracts
from modelguard.data.preprocess import preprocess_complaints


def test_preprocess_and_contracts_pass(
    processed_synthetic_df: pd.DataFrame,
) -> None:
    report = validate_data_contracts(processed_synthetic_df, min_rows_per_split=20)
    assert report.passed is True
    assert set(report.split_date_ranges.keys()) == {"train", "calibration", "test", "monitor"}
    assert all(c.passed for c in report.checks)


def test_contracts_detect_temporal_leakage(
    processed_synthetic_df: pd.DataFrame,
) -> None:
    corrupted = processed_synthetic_df.copy()
    # Force a test row to have a date inside train window -> violates strict chronological order
    test_idx = corrupted[corrupted["split"] == "test"].index[0]
    corrupted.loc[test_idx, "date_received"] = pd.Timestamp("2023-05-01")
    report = validate_data_contracts(corrupted, min_rows_per_split=20)
    assert report.passed is False
    chrono_check = next(c for c in report.checks if c.name == "strict_chronological_separation")
    assert chrono_check.passed is False


def test_contracts_detect_duplicate_ids(
    processed_synthetic_df: pd.DataFrame,
) -> None:
    corrupted = pd.concat([processed_synthetic_df, processed_synthetic_df.iloc[[0]]], ignore_index=True)
    report = validate_data_contracts(corrupted, min_rows_per_split=20)
    assert report.passed is False
    dup_check = next(c for c in report.checks if c.name == "unique_complaint_ids")
    assert dup_check.passed is False


def test_preprocess_removes_short_narratives(synthetic_pipeline_config: PipelineConfig) -> None:
    raw = pd.DataFrame(
        [
            {
                "complaint_id": "1",
                "date_received": "2023-06-01",
                "product": "Mortgage",
                "complaint_what_happened": "Too short",
                "submitted_via": "Web",
                "state": "NC",
            },
            {
                "complaint_id": "2",
                "date_received": "2023-06-02",
                "product": "Mortgage",
                "complaint_what_happened": "My mortgage servicer misapplied my escrow payment on 06/01/2023 for $400.",
                "submitted_via": "Web",
                "state": "NC",
            },
        ]
    )
    synthetic_pipeline_config.data.min_class_samples = 1
    df, meta = preprocess_complaints(raw, synthetic_pipeline_config)
    assert len(df) == 1
    assert meta["short_narrative_removed"] == 1
    assert df.iloc[0]["has_currency_mention"] == 1
    assert df.iloc[0]["has_date_mention"] == 1
    assert df.iloc[0]["region"] == "South"
