"""Canonical taxonomy consolidation, structural feature extraction, and strict temporal splitting."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from modelguard.config import PipelineConfig

REDACTION_PATTERN = re.compile(r"\bX{2,}\b", re.IGNORECASE)
CURRENCY_PATTERN = re.compile(r"\$\s?\d[\d,]*(?:\.\d{2})?")
DATE_PATTERN = re.compile(r"\b(?:\d{1,2}/\d{1,2}/\d{2,4}|\d{4}-\d{2}-\d{2})\b")

US_REGION_MAP: dict[str, str] = {
    **dict.fromkeys(["CT", "ME", "MA", "NH", "RI", "VT", "NJ", "NY", "PA"], "Northeast"),
    **dict.fromkeys(
        ["IL", "IN", "MI", "OH", "WI", "IA", "KS", "MN", "MO", "NE", "ND", "SD"], "Midwest"
    ),
    **dict.fromkeys(
        [
            "DE",
            "FL",
            "GA",
            "MD",
            "NC",
            "SC",
            "VA",
            "DC",
            "WV",
            "AL",
            "KY",
            "MS",
            "TN",
            "AR",
            "LA",
            "OK",
            "TX",
        ],
        "South",
    ),
    **dict.fromkeys(
        ["AZ", "CO", "ID", "MT", "NV", "NM", "UT", "WY", "AK", "CA", "HI", "OR", "WA"], "West"
    ),
}


def compute_text_features(narratives: pd.Series) -> pd.DataFrame:
    """Compute lightweight structural & redaction features for drift and slice auditing."""
    texts = narratives.fillna("").astype(str)
    char_count = texts.str.len().astype(int)
    word_count = texts.str.split().str.len().clip(lower=1).astype(int)
    redaction_count = texts.apply(lambda t: len(REDACTION_PATTERN.findall(t))).astype(int)
    redaction_ratio = (redaction_count / word_count).astype(float)
    uppercase_ratio = texts.apply(
        lambda t: sum(1 for c in t if c.isupper()) / max(len(t), 1)
    ).astype(float)
    has_currency = texts.apply(lambda t: int(bool(CURRENCY_PATTERN.search(t)))).astype(int)
    has_date = texts.apply(lambda t: int(bool(DATE_PATTERN.search(t)))).astype(int)

    return pd.DataFrame(
        {
            "char_count": char_count,
            "word_count": word_count,
            "redaction_count": redaction_count,
            "redaction_ratio": redaction_ratio,
            "uppercase_ratio": uppercase_ratio,
            "has_currency_mention": has_currency,
            "has_date_mention": has_date,
        },
        index=narratives.index,
    )


def map_region(state: Any) -> str:
    if not isinstance(state, str):
        return "Other/Unknown"
    return US_REGION_MAP.get(state.strip().upper(), "Other/Unknown")


def assign_length_bucket(word_count: pd.Series) -> pd.Series:
    return pd.cut(
        word_count,
        bins=[0, 60, 150, 300, np.inf],
        labels=["Short (<=60w)", "Medium (61-150w)", "Long (151-300w)", "Very Long (>300w)"],
        include_lowest=True,
    ).astype(str)


def assign_redaction_bucket(redaction_ratio: pd.Series) -> pd.Series:
    return pd.cut(
        redaction_ratio,
        bins=[-0.001, 0.0, 0.04, 0.10, np.inf],
        labels=["None (0%)", "Low (0-4%)", "Moderate (4-10%)", "High (>10%)"],
        include_lowest=True,
    ).astype(str)


def preprocess_complaints(
    raw_df: pd.DataFrame, cfg: PipelineConfig
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean narratives, map canonical products, enrich slice features, and enforce temporal splits."""
    df = raw_df.copy()
    initial_rows = len(df)

    df["complaint_id"] = df["complaint_id"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["complaint_id"]).reset_index(drop=True)
    dedup_removed = initial_rows - len(df)

    df["narrative"] = df["complaint_what_happened"].fillna("").astype(str).str.strip()
    df["narrative_clean"] = df["narrative"].str.replace(r"\s+", " ", regex=True)

    # Filter out ultra-short narratives lacking semantic content
    df = df[df["narrative_clean"].str.len() >= cfg.data.min_narrative_chars].copy()
    short_removed = (initial_rows - dedup_removed) - len(df)

    # Parse ISO dates strictly
    df["date_received"] = pd.to_datetime(df["date_received"], errors="coerce", utc=True).dt.tz_localize(None)
    df = df.dropna(subset=["date_received"]).copy()
    df["year_month"] = df["date_received"].dt.strftime("%Y-%m")

    # Canonical product mapping
    product_map = cfg.data.product_mapping
    if product_map:
        df["target_product"] = df["product"].map(product_map)
        unmapped_counts = df[df["target_product"].isna()]["product"].value_counts().to_dict()
        df = df.dropna(subset=["target_product"]).copy()
    else:
        df["target_product"] = df["product"].astype(str)
        unmapped_counts = {}

    # Enforce minimum class frequency across the dataset
    class_counts = df["target_product"].value_counts()
    valid_classes = class_counts[class_counts >= cfg.data.min_class_samples].index.tolist()
    dropped_rare_classes = class_counts[class_counts < cfg.data.min_class_samples].to_dict()
    df = df[df["target_product"].isin(valid_classes)].copy()

    # Slice metadata & structural features
    df["submitted_via"] = (
        df["submitted_via"].fillna("Unknown").astype(str)
        if "submitted_via" in df.columns
        else "Unknown"
    )
    df["state"] = df["state"].fillna("Unknown").astype(str) if "state" in df.columns else "Unknown"
    df["region"] = df["state"].apply(map_region)
    df["issue"] = df["issue"].fillna("Unknown").astype(str) if "issue" in df.columns else "Unknown"

    feat_df = compute_text_features(df["narrative_clean"])
    df = pd.concat([df, feat_df], axis=1)
    df["length_bucket"] = assign_length_bucket(df["word_count"])
    df["redaction_bucket"] = assign_redaction_bucket(df["redaction_ratio"])

    # Strict chronological split assignment
    s = cfg.splits
    d = df["date_received"]
    conditions = [
        (d >= pd.Timestamp(s.train_start)) & (d <= pd.Timestamp(s.train_end)),
        (d >= pd.Timestamp(s.calibration_start)) & (d <= pd.Timestamp(s.calibration_end)),
        (d >= pd.Timestamp(s.test_start)) & (d <= pd.Timestamp(s.test_end)),
        (d >= pd.Timestamp(s.monitor_start)) & (d <= pd.Timestamp(s.monitor_end)),
    ]
    choices = ["train", "calibration", "test", "monitor"]
    df["split"] = np.select(conditions, choices, default="out_of_range")
    df = df[df["split"] != "out_of_range"].copy()

    # Enforce deterministic per-month cap if cached raw data exceeds configured samples_per_month
    cap = cfg.data.samples_per_month
    if cap > 0:
        capped_groups = [
            grp.sample(n=cap, random_state=cfg.project.random_seed) if len(grp) > cap else grp
            for _, grp in df.groupby("year_month", sort=True)
        ]
        df = pd.concat(capped_groups, ignore_index=True)

    df = df.sort_values("date_received").reset_index(drop=True)

    metadata = {
        "initial_rows": int(initial_rows),
        "dedup_removed": int(dedup_removed),
        "short_narrative_removed": int(short_removed),
        "unmapped_products_dropped": {str(k): int(v) for k, v in unmapped_counts.items()},
        "rare_classes_dropped": {str(k): int(v) for k, v in dropped_rare_classes.items()},
        "retained_rows": int(len(df)),
        "retained_classes": sorted(df["target_product"].unique().tolist()),
        "split_counts": {k: int(v) for k, v in df["split"].value_counts().to_dict().items()},
    }
    return df, metadata


def save_processed_splits(df: pd.DataFrame, processed_dir: str | Path) -> dict[str, Path]:
    """Persist processed temporal splits as Parquet files."""
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for split_name in ("train", "calibration", "test", "monitor"):
        sub = df[df["split"] == split_name].reset_index(drop=True)
        path = out_dir / f"{split_name}.parquet"
        sub.to_parquet(path, index=False)
        paths[split_name] = path
    full_path = out_dir / "all_processed.parquet"
    df.to_parquet(full_path, index=False)
    paths["all"] = full_path
    return paths
