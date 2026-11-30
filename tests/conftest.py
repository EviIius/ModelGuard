"""Deterministic synthetic CFPB-like complaint fixtures for fast offline testing."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from modelguard.config import DataConfig, ModelingConfig, PipelineConfig, SplitsConfig
from modelguard.data.preprocess import preprocess_complaints

PRODUCT_TEMPLATES: dict[str, list[str]] = {
    "Credit reporting or other personal consumer reports": [
        "My credit report shows an inaccurate late payment from XXXX that I disputed with the credit bureau.",
        "Experian and Equifax failed to remove a fraudulent hard inquiry from my personal credit file after identity theft.",
        "The consumer reporting agency verified an obsolete collection account on my credit history without documentation.",
        "Unauthorized accounts appeared on my credit report and the bureau refused to block the identity theft tradelines.",
    ],
    "Debt collection": [
        "A third party debt collector keeps calling my workplace about an old medical bill they cannot validate.",
        "The collection agency threatened to sue me for a time barred debt and refused to provide written verification.",
        "I sent a cease and desist letter to the debt collector regarding an unknown balance of $450 from XXXX.",
        "Harassing robocalls from a collection firm demanding payment on a debt that was already settled years ago.",
    ],
    "Mortgage": [
        "My mortgage servicer misapplied my escrow payment and raised my monthly home loan payment without notice.",
        "During refinancing the lender delayed closing and charged junk origination fees on our residential mortgage.",
        "The mortgage company failed to pay my property taxes from the escrow account causing a foreclosure warning.",
        "Loan modification paperwork for my home mortgage was lost three times by the servicing department.",
    ],
    "Checking or savings account": [
        "The bank froze my checking account without warning and held my direct deposit payroll check for two weeks.",
        "Unexpected overdraft fees were charged on my savings and checking accounts despite overdraft protection.",
        "A fraudulent debit card ATM withdrawal drained $800 from my checking account and the bank denied my claim.",
        "I tried closing my savings account at the branch after unauthorized ACH debits posted to my balance.",
    ],
}

CHANNELS = ["Web", "Referral", "Phone"]
STATES = ["NC", "CA", "NY", "TX", "IL", "FL", "WA", "PA"]


def build_synthetic_raw_cfpb(n_per_split: int = 160, seed: int = 42) -> pd.DataFrame:
    """Create a deterministic multi-year raw CFPB-shaped dataframe spanning 2023-2026."""
    rng = np.random.default_rng(seed)
    windows = [
        (date(2023, 2, 1), 450, n_per_split * 2),  # train
        (date(2024, 7, 5), 160, n_per_split),  # calibration
        (date(2025, 1, 5), 160, n_per_split),  # test
        (date(2025, 7, 5), 420, n_per_split * 2),  # monitor (multi-month)
    ]
    products = list(PRODUCT_TEMPLATES.keys())
    rows = []
    cid = 100000
    for start_d, span_days, count in windows:
        for _ in range(count):
            cid += 1
            prod = products[int(rng.integers(0, len(products)))]
            templates = PRODUCT_TEMPLATES[prod]
            base_text = templates[int(rng.integers(0, len(templates)))]
            extra_words = [
                "Please investigate promptly.",
                "Account number XXXX-XXXX was affected on 04/12/2025.",
                "I contacted customer support twice and received no resolution.",
                "This issue caused $320 in financial harm to my household budget.",
            ]
            suffix = extra_words[int(rng.integers(0, len(extra_words)))]
            rec_date = start_d + timedelta(days=int(rng.integers(0, span_days)))
            rows.append(
                {
                    "complaint_id": str(cid),
                    "date_received": rec_date.isoformat(),
                    "product": prod,
                    "sub_product": "General",
                    "issue": "Dispute",
                    "sub_issue": "Escalation",
                    "company_response": "Closed with explanation",
                    "submitted_via": CHANNELS[int(rng.integers(0, len(CHANNELS)))],
                    "state": STATES[int(rng.integers(0, len(STATES)))],
                    "timely": "Yes",
                    "complaint_what_happened": f"{base_text} {suffix}",
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture()
def synthetic_pipeline_config(tmp_path: Path) -> PipelineConfig:
    return PipelineConfig(
        data=DataConfig(
            source="local_parquet",
            raw_cache_path=tmp_path / "raw.parquet",
            processed_dir=tmp_path / "processed",
            min_narrative_chars=25,
            min_class_samples=20,
            product_mapping={
                "Credit reporting or other personal consumer reports": "Credit Reporting",
                "Debt collection": "Debt Collection",
                "Mortgage": "Mortgage",
                "Checking or savings account": "Checking & Savings",
            },
        ),
        splits=SplitsConfig(),
        modeling=ModelingConfig(
            embedding_model="offline-hashing-encoder",
            embedding_cache_dir=tmp_path / "embeddings",
            tfidf_max_features_word=1500,
            tfidf_max_features_char=1000,
            conformal_alpha=0.10,
            abstention_confidence_floor=0.55,
            mlflow_tracking_uri=f"file://{tmp_path / 'mlruns'}",
            champion_dir=tmp_path / "champion",
            validation_bundle_path=tmp_path / "validation_bundle.json",
            frontend_bundle_path=tmp_path / "frontend_bundle.json",
            reports_dir=tmp_path / "reports",
            stress_test_sample_size=60,
            n_emerging_topics=4,
        ),
    )


@pytest.fixture()
def processed_synthetic_df(synthetic_pipeline_config: PipelineConfig) -> pd.DataFrame:
    raw = build_synthetic_raw_cfpb(n_per_split=140, seed=42)
    df, _ = preprocess_complaints(raw, synthetic_pipeline_config)
    return df
