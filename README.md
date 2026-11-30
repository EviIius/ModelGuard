# ModelGuard — Universal SR 11-7 ML Validation Workbench & Financial Complaint NLP Platform

> **What It Does:** Drop in **any binary or multi-class classifier's predictions CSV** (right in the browser on GitHub Pages or via `modelguard audit`) to run post-hoc Temperature Scaling, Split Conformal Prediction, sub-population slice disparity audits, PSI drift monitoring, and auto-generated SR 11-7 validation reports — anchored by a full end-to-end **2023–2026 CFPB Consumer Complaint NLP case study** proving **v1 Drift Detection (`RED`) → v2 Remediation (`+14.25pp` Macro-F1, `90.5%` conformal coverage, `\$305k/yr` ROI)**.

---

## 1. Flagship Proof: CFPB v1 (`RED`) → v2 Remediated (`2023–2026`, 8,200 Real Narratives)

Trained and audited across **41 chronological monthly cohorts (`2023-01` → `2026-05`)** with zero temporal leakage (`train`: 2023-01–2024-06, `calibration`: 2024-07–2024-12, `test`: 2025-01–2025-06, `monitor`: 2025-07–2026-05):

### v1 Champion vs. Challenger Benchmark (Out-of-Time Test: `2025-H1`)

| Model | Family | Macro-F1 | Accuracy | ECE (Before → After) | Conformal Cov. ($\alpha=0.10$) | Avg Set | P50 Latency | Est. $/1k |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Hybrid Fusion (TF-IDF + MiniLM-L6-v2)** | Lexical + Semantic Ensemble | **0.6308** | 85.67% | 0.0715 → **0.0278** | 88.1% | 1.05 | 9.6 ms | $0.0030 |
| TF-IDF + Calibrated LinearSVC | Lexical Margin | 0.6303 | **85.75%** | 0.0581 → 0.0339 | **88.8%** | 1.06 | 9.5 ms | $0.0005 |
| TF-IDF + Logistic Regression *(Baseline)* | Lexical Linear | 0.6217 | 79.50% | 0.0611 → 0.0503 | 85.3% | 1.14 | 4.0 ms | $0.0005 |
| MiniLM-L6-v2 + Logistic Regression | Semantic Linear | 0.5788 | 74.83% | 0.0496 → 0.0496 | 88.5% | 1.53 | 0.2 ms | $0.0030 |
| MiniLM-L6-v2 + LightGBM | Semantic GBDT | 0.5707 | 84.42% | 0.1121 → 0.0321 | 86.7% | 1.06 | 1.4 ms | $0.0030 |

### Closing the SR 11-7 Loop: Drift Caught (`RED`) → v2 Remediation Verified (`2026-03`–`2026-05` Holdout)

In **January 2026**, real CFPB complaint mix shifted sharply toward `Bank / Card / Money` (+9.77pp) and `Debt / Collection / Validation` (+6.30pp). ModelGuard's SR 11-7 monitor caught the break (**Feature PSI = `0.5597`**, **MiniLM Centroid Shift = `0.0815`**, static coverage collapsing to `59.9%`) and triggered two engineered remediations evaluated strictly out-of-time on **`2026-03` → `2026-05` (`n = 600`)**:

| Control / Metric | v1 (Static Pre-Drift) | v2 (ACI + Rolling Retrain) | Measured Impact |
|---|---:|---:|---:|
| **Post-Drift Conformal Coverage (`2026-01`–`05`, ACI)** | 59.9% | **90.2%** | **+30.3pp** (restored to 90% nominal target) |
| **Holdout Macro-F1 (`2026-03`–`05`)** | 0.5733 | **0.7158** | **+14.25pp** (`Debt Collection` +35.0pp, `Money Transfers` +29.1pp) |
| **Holdout Accuracy (`2026-03`–`05`)** | 52.33% | **74.50%** | **+22.17pp** |
| **Holdout Calibration Error (ECE)** | 0.2083 | **0.0308** | **-85.2%** calibration error reduction |
| **Holdout Conformal Coverage (`2026-03`–`05`)** | 60.7% | **90.5%** | **+29.8pp** |
| **Optimal Abstention Economics** (`$45` misroute / `$8` review / 100k vol) | `$6.45`/doc (naive auto) | **`$3.40`/doc** (75% cutoff, 17.7% escalated) | **`$305,000`/yr saved** (-47% operating cost) |

Additional controls verified on real data:
- **Redaction Robustness:** Removing all CFPB `XXXX` redaction tokens across 400 test complaints flipped only **1.25%** of predictions (`0.50%` under 5% typos).
- **Live Semantic OOD Gate:** Non-financial text scores `cosine_distance = 0.9295 > 0.6308` (99.9th calibration percentile) and is blocked via `ABSTAIN_HUMAN_REVIEW`.

Full auto-generated reports: [reports/validation_report.md](reports/validation_report.md) · [reports/model_card.md](reports/model_card.md).

---

## 2. Use ModelGuard on Your Own Model (BYO-CSV Workbench)

You do **not** need CFPB data to use ModelGuard. Audit any binary or multi-class classifier (fraud, credit risk, churn, support NLP) in two ways:

### Option A — Zero-Backend Browser Workbench (GitHub Pages Ready)
Open the **Audit Your Own Data (CSV)** tab in the React Governance Console:
- Drag and drop any `.csv` with `y_true` + `prob` (binary) or `prob_<class>` columns + optional `date` & categorical slice columns (or click one of the 2 built-in sample CSVs).
- Runs **100% client-side in TypeScript** (Golden-Section Temperature Scaling, Split Conformal LAC, Slice Disparity, Monthly PSI Drift, live SR 11-7 threshold sliders, and 1-click Markdown Validation Report export).

### Option B — Python CLI & FastAPI Endpoint
```bash
# Audit any local CSV or Parquet predictions file from the CLI
uv run modelguard audit path/to/my_predictions.csv --alpha 0.10 --output-json audit.json

# Or POST a CSV to the FastAPI service
curl -X POST http://localhost:8000/api/audit/csv -F "file=@my_predictions.csv"
```

---

## Architecture

```mermaid
flowchart LR
    A["CFPB Archive (2023–2026) OR Any BYO Predictions CSV"] --> B["Zero-Leakage Temporal Contracts"]
    B --> C["5-Challenger Benchmark + MLflow SQLite"]
    C --> D["Temperature Scaling + Split Conformal / ACI"]
    D --> E["SR 11-7 Slice, Perturbation & Drift Audit"]
    E --> F["v1 -> v2 Remediation & Dollar ROI Optimizer"]
    F --> G["Validation Report, Model Card & JSON Bundle"]
    G --> H["FastAPI API + GitHub-Pages-Ready React Console"]
```

---

## Responsible-AI & CFPB Selection-Bias Disclosure

- **Non-Representative Sample:** Per CFPB documentation, the Consumer Complaint Database is *not* a statistically representative sample of all U.S. consumer financial experiences. ModelGuard must never be used to estimate population-level consumer harm prevalence.
- **Data Provenance Note (2026):** Because the live 2026 CFPB Search API and bulk CSV no longer serve the `Consumer complaint narrative` column, ModelGuard ingests verbatim historical CFPB narratives from the public Hugging Face Parquet archive (`Mouwiya/cfpb-consumer-complaints`, spanning through `2026-06`) while retaining official CFPB API client support.
- **No PII Re-Identification:** Exclusively uses public fields; zero re-identification attempted.

---

## Quickstart & Reproducibility

```bash
# 1. Setup
uv sync
cd frontend && npm install && cd ..

# 2. Run full CFPB pipeline (Ingest -> Train -> Audit -> Drift -> v2 Remediation -> Reports)
make pipeline

# 3. Serve live FastAPI + React Governance Console (or `docker compose up --build`)
make frontend-build
make serve

# 4. Run all automated checks (ruff + 15 pytest tests + frontend tsc/build/Vitest)
make check
```