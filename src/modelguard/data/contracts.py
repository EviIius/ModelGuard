"""Pre-training data quality contracts and zero-leakage temporal assertions."""

from __future__ import annotations

from typing import Any

import pandas as pd
from pydantic import BaseModel

REQUIRED_COLUMNS = {
    "complaint_id",
    "date_received",
    "year_month",
    "target_product",
    "narrative_clean",
    "submitted_via",
    "region",
    "word_count",
    "redaction_ratio",
    "split",
}


class ContractCheckResult(BaseModel):
    name: str
    passed: bool
    detail: str


class DataQualityReport(BaseModel):
    passed: bool
    total_rows: int
    class_distribution: dict[str, int]
    split_date_ranges: dict[str, dict[str, str]]
    checks: list[ContractCheckResult]


def validate_data_contracts(df: pd.DataFrame, min_rows_per_split: int = 20) -> DataQualityReport:
    """Validate schema integrity, class presence, and strict chronological separation."""
    checks: list[ContractCheckResult] = []

    missing_cols = sorted(REQUIRED_COLUMNS - set(df.columns))
    checks.append(
        ContractCheckResult(
            name="required_schema",
            passed=len(missing_cols) == 0,
            detail="All required columns present" if not missing_cols else f"Missing: {missing_cols}",
        )
    )

    if missing_cols:
        return DataQualityReport(
            passed=False,
            total_rows=len(df),
            class_distribution={},
            split_date_ranges={},
            checks=checks,
        )

    # Duplicate ID check
    dup_ids = int(df["complaint_id"].duplicated().sum())
    checks.append(
        ContractCheckResult(
            name="unique_complaint_ids",
            passed=dup_ids == 0,
            detail=f"{dup_ids} duplicate complaint_id rows detected",
        )
    )

    # Non-empty narratives
    empty_narratives = int((df["narrative_clean"].fillna("").str.len() == 0).sum())
    checks.append(
        ContractCheckResult(
            name="non_empty_narratives",
            passed=empty_narratives == 0,
            detail=f"{empty_narratives} empty narratives detected",
        )
    )

    # Split presence & minimum volume
    split_order = ["train", "calibration", "test", "monitor"]
    split_counts = df["split"].value_counts().to_dict()
    missing_or_small = [
        s for s in split_order if int(split_counts.get(s, 0)) < min_rows_per_split
    ]
    checks.append(
        ContractCheckResult(
            name="split_volume_sufficiency",
            passed=len(missing_or_small) == 0,
            detail=(
                f"All 4 temporal splits exceed {min_rows_per_split} rows"
                if not missing_or_small
                else f"Insufficient rows in splits: {missing_or_small}"
            ),
        )
    )

    # Zero ID overlap across splits
    split_id_sets = {
        s: set(df.loc[df["split"] == s, "complaint_id"].tolist()) for s in split_order
    }
    overlap_count = 0
    for i, s1 in enumerate(split_order):
        for s2 in split_order[i + 1 :]:
            overlap_count += len(split_id_sets[s1] & split_id_sets[s2])
    checks.append(
        ContractCheckResult(
            name="zero_cross_split_id_leakage",
            passed=overlap_count == 0,
            detail=f"{overlap_count} overlapping complaint IDs across splits",
        )
    )

    # Strict chronological ordering: max(train) < min(cal) <= max(cal) < min(test) <= max(test) < min(monitor)
    date_ranges: dict[str, dict[str, str]] = {}
    chronological_ok = True
    prev_max: pd.Timestamp | None = None
    chronological_notes: list[str] = []
    for s in split_order:
        sub_dates = pd.to_datetime(df.loc[df["split"] == s, "date_received"])
        if sub_dates.empty:
            chronological_ok = False
            chronological_notes.append(f"{s} empty")
            continue
        cur_min, cur_max = sub_dates.min(), sub_dates.max()
        date_ranges[s] = {
            "min": cur_min.strftime("%Y-%m-%d"),
            "max": cur_max.strftime("%Y-%m-%d"),
            "rows": str(len(sub_dates)),
        }
        if prev_max is not None and cur_min <= prev_max:
            chronological_ok = False
            chronological_notes.append(f"{s} min {cur_min.date()} <= prior max {prev_max.date()}")
        prev_max = cur_max

    checks.append(
        ContractCheckResult(
            name="strict_chronological_separation",
            passed=chronological_ok,
            detail=(
                "train < calibration < test < monitor strictly ordered"
                if chronological_ok
                else "; ".join(chronological_notes)
            ),
        )
    )

    # All classes represented in train, calibration, and test
    train_classes = set(df.loc[df["split"] == "train", "target_product"].unique())
    missing_class_splits: list[str] = []
    for s in ("calibration", "test"):
        s_classes = set(df.loc[df["split"] == s, "target_product"].unique())
        diff = train_classes - s_classes
        if diff:
            missing_class_splits.append(f"{s} missing {sorted(diff)}")
    checks.append(
        ContractCheckResult(
            name="class_coverage_across_splits",
            passed=len(missing_class_splits) == 0,
            detail=(
                f"All {len(train_classes)} canonical classes present across train/calibration/test"
                if not missing_class_splits
                else "; ".join(missing_class_splits)
            ),
        )
    )

    all_passed = all(c.passed for c in checks)
    class_dist: dict[str, Any] = {
        str(k): int(v) for k, v in df["target_product"].value_counts().to_dict().items()
    }
    return DataQualityReport(
        passed=all_passed,
        total_rows=int(len(df)),
        class_distribution=class_dist,
        split_date_ranges=date_ranges,
        checks=checks,
    )
