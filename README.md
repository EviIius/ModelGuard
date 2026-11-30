# ModelGuard — Financial Complaint NLP, Conformal Abstention & SR 11-7 Validation Platform

> **Business & Model Risk Question:** Can a consumer financial complaint triage system automatically route clear narratives to the right product desk while mathematically guaranteeing uncertainty coverage, rejecting out-of-distribution inputs, detecting real-world post-deployment drift, and auditing itself against SR 11-7-inspired Model Risk Management controls?

---

## Key Empirical Findings (Real CFPB Corpus, 2023–2026)

Evaluated on **8,200 real verbatim CFPB consumer complaint narratives** across **41 monthly cohorts (`2023-01` → `2026-05`)** using strict zero-leakage chronological splits (`train`: 2023-01–2024-06, `calibration`: 2024-07–2024-12, `test`: 2025-01–2025-06, `monitor`: 2025-07–2026-05):

| Model | Family | OOT Macro-F1 | Weighted-F1 | Accuracy | ECE (Before → After) | Conformal Cov. ($\alpha=0.10$) | Avg Set Size | P50 Latency | Est. $/1k |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Hybrid Fusion (TF-IDF + MiniLM-L6-v2)** | Lexical + Semantic Ensemble | **0.6308** | **0.8454** | 85.67% | 0.0715 → **0.0278** | 88.1% | 1.05 | 10.1 ms | $0.0030 |
| TF-IDF + Calibrated LinearSVC | Lexical Margin | 0.6303 | 0.8451 | **85.75%** | 0.0581 → 0.0339 | **88.8%** | 1.06 | 9.2 ms | $0.0005 |
| TF-IDF + Logistic Regression *(Baseline)* | Lexical Linear | 0.6217 | 0.8086 | 79.50% | 0.0611 → 0.0503 | 85.3% | 1.14 | 3.9 ms | $0.0005 |
| MiniLM-L6-v2 + Logistic Regression | Semantic Linear | 0.5788 | 0.7816 | 74.83% | 0.0496 → 0.0496 | 88.5% | 1.53 | 0.2 ms | $0.0030 |
| MiniLM-L6-v2 + LightGBM | Semantic GBDT | 0.5707 | 0.8292 | 84.42% | 0.1121 → 0.0321 | 86.7% | 1.06 | 1.5 ms | $0.0030 |

### Why This Project Matters (Honest MRM Verdict: `REJECTED_REMEDIATION_REQUIRED`)

Rather than cherry-picking an easy synthetic benchmark to force an all-green badge, **ModelGuard's automated SR 11-7 gate suite legitimately issued a `RED` remediation verdict** on real CFPB data by surfacing four concrete production risks:

1. **Calibration & Conformal Abstention Work as Designed (`GREEN`):** Temperature scaling ($T = 0.707$) cut out-of-time ECE by **61%** (`0.0715 → 0.0278`), and Split Conformal Prediction achieved **88.1%** empirical coverage (nominal 90%). Auto-routing `92.7%` of complaints reached **88.85% accuracy**, while the `7.3%` deferred to human review had only **45.45% top-1 accuracy**.
2. **Spurious Redaction Independence Verified (`GREEN`):** Stripping all CFPB `XXXX` redaction tokens across 400 test complaints flipped only **1.25%** of predictions (`0.50%` under 5% typo noise), confirming the classifier does not rely on masking artifacts.
3. **Minority-Class & Short-Narrative Vulnerability Caught (`RED` / `AMBER`):** Because `Credit Reporting` represents **78.5%** of 2025-H1 complaints, minority `Money Transfers & P2P` achieved only `0.293` F1 (pulling Macro-F1 to `0.6308` vs. the `0.720` gate), and short narratives (`<= 60` words) lagged overall Macro-F1 by `0.134`.
4. **Real 2025–2026 Production Distribution Shift Caught (`RED`):** Replaying 11 monthly post-cutoff cohorts (`2025-07` → `2026-05`) detected a sharp real-world shift in January 2026 (**Peak Feature PSI = `0.5597`**, **MiniLM Centroid Shift = `0.0815`**, **Rolling Macro-F1 Drop = `-0.1739`**), driven by rising `Bank / Card / Money` (+9.77pp), `Debt / Collection / Validation` (+6.30pp), and `Loan / Payment / Mortgage` (+5.64pp) complaint volumes.

Full auto-generated governance artifacts live in [reports/validation_report.md](reports/validation_report.md) and [reports/model_card.md](reports/model_card.md).

---

## Architecture

```mermaid
flowchart LR
    A["CFPB Narrative Archive (2023–2026)"] --> B["Ingestion & Zero-Leakage Contracts"]
    B --> C["Temporal Splits: Train / Cal / Test / Monitor"]
    C --> D["5-Challenger Benchmark + MLflow SQLite"]
    C --> E["Temperature Scaling & Split Conformal"]
    D --> E
    E --> F["Champion Artifact + OOD Centroids"]
    F --> G["SR 11-7 Slice & Perturbation Audit"]
    F --> H["Monthly PSI, MMD Drift & c-TF-IDF Themes"]
    G --> I["Validation Report, Model Card & JSON Bundle"]
    H --> I
    F --> J["FastAPI Triage & Governance API"]
    I --> J
    J --> K["React 19 + TypeScript Governance Console"]
```

### Key Capabilities

- **Zero-Leakage Temporal Pipeline (`src/modelguard/data/`):** Enforces schema, deduplication, and strict chronological ordering (`max(train) < min(cal) <= max(cal) < min(test) < min(monitor)`) before a single model trains.
- **CPU-Optimized Modern NLP (`src/modelguard/models/`):** Combines Word+Char TF-IDF linear models with ONNX-accelerated `sentence-transformers/all-MiniLM-L6-v2` embeddings (`fastembed`, length-sorted batching, SHA-256 disk caching), LightGBM, and a calibrated Hybrid Lexical-Semantic Fusion champion — plus an optional OpenAI-compatible/Ollama zero-shot LLM challenger adapter.
- **Uncertainty & OOD Gating (`calibration.py`, `conformal.py`, `attributions.py`):** Post-hoc Temperature Scaling, Split Conformal Prediction (LAC/APS), exact per-token linear TF-IDF attributions mapped to character highlight spans, and 99th-percentile cosine distance OOD rejection (tested live: non-financial text triggers `cosine_distance = 0.913 > 0.631` → `ABSTAIN_HUMAN_REVIEW`).
- **SR 11-7 Validation & Drift Engine (`validation/`, `monitoring/`, `topics/`):** Versioned YAML governance policy (`configs/governance_thresholds.yaml`), 4-dimension slice disparity audits, 4-way perturbation stress tests, monthly PSI + RBF-MMD + cosine centroid shift replay, and c-TF-IDF emerging theme clustering.
- **Interactive Governance Console (`frontend/`):** React 19 + TypeScript + Vite + Recharts UI with 4 views (*Scorecard & Challengers*, *Live Triage Sandbox*, *Drift & Emerging Themes*, *Slice Audit & Model Card*), supporting both live FastAPI inference and static snapshot hosting.

---

## Limitations & Responsible-AI Disclosure

- **CFPB Selection Bias:** Per the Consumer Financial Protection Bureau, the Consumer Complaint Database is *not* a statistically representative sample of all consumer financial experiences. ModelGuard outputs must never be interpreted as measuring population-level consumer harm prevalence.
- **Narrative Consent Bias:** Modeling is restricted to public complaints where consumers opted in to publish narratives.
- **Data Provenance Note (2026):** Because the live CFPB Search API and bulk CSV no longer serve the `Consumer complaint narrative` column in 2026, ModelGuard ingests real verbatim historical CFPB narratives from the public Hugging Face Parquet archive (`Mouwiya/cfpb-consumer-complaints`, spanning through `2026-06`) while retaining official CFPB API client support.
- **No PII Re-Identification:** Only public CFPB fields are used; zero re-identification is attempted.

---

## Quickstart & Reproducibility

### 1. Setup Environment
```bash
uv sync
cd frontend && npm install && cd ..
```

### 2. Run Full Pipeline (Ingest → Train → Calibrate → Audit → Drift → Reports)
```bash
make pipeline
```
*(Optional: set `MODELGUARD_LLM_API_URL`, `MODELGUARD_LLM_API_KEY`, and `MODELGUARD_LLM_MODEL` to include the live zero-shot LLM challenger benchmark.)*

### 3. Launch Live API & Governance Console
```bash
# Terminal 1: FastAPI backend (serves compiled frontend when frontend/dist exists)
make frontend-build
make serve

# Or run via Docker Compose
docker compose up --build
```
Open `http://localhost:8000` (API docs at `http://localhost:8000/docs`).

### 4. Run Automated Tests & Linters
```bash
make check
# Equivalent to:
#   uv run ruff check src tests
#   uv run pytest -v
#   cd frontend && npm run build && npm test
```