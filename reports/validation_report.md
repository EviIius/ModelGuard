# ModelGuard — SR 11-7 Model Validation Report

**Generated (UTC):** 2026-11-30 06:52 UTC
**Champion Model:** Hybrid Fusion (TF-IDF + MiniLM-L6-v2) (`hybrid_fusion`)
**Governance Framework:** SR 11-7 / Internal MRM NLP Validation Standard (v1.0.0)
**Overall Validation Decision:** **REJECTED_REMEDIATION_REQUIRED (RED)**

> 4 critical control(s) breached RED threshold; remediation required before deployment.

---

## 1. Executive Summary & Governance Scorecard

| Control Gate | Observed | Green Target | Status | Action / Remediation |
|---|---:|---:|:---:|---|
| Champion out-of-time Macro-F1 performance | `0.6308` | `>= 0.720` | **RED** | Re-evaluate feature representation, class imbalance weighting, or taxonomy consolidation. |
| Champion Macro-F1 lift over TF-IDF Logistic Regression baseline | `0.0091` | `>= 0.005` | **GREEN** | Control satisfied. |
| Post-calibration Expected Calibration Error (ECE) on out-of-time test split | `0.0278` | `<= 0.045` | **GREEN** | Control satisfied. |
| Absolute gap between empirical conformal set coverage and nominal (1 - alpha) | `0.0192` | `<= 0.035` | **GREEN** | Control satisfied. |
| Maximum Macro-F1 shortfall of any operational slice vs. overall test Macro-F1 | `0.1343` | `<= 0.080` | **AMBER** | Audit underperforming slice (channel/length/region), inspect label noise, and consider routing overrides. |
| Worst-case prediction flip rate across typo, case, and redaction-masking stress tests | `0.0125` | `<= 0.080` | **GREEN** | Control satisfied. |
| Peak Population Stability Index (PSI) across structural input features in monitoring cohorts | `0.5597` | `<= 0.100` | **RED** | Investigate upstream intake channel or CFPB narrative length/redaction policy changes. |
| Peak semantic embedding centroid cosine drift across monitoring cohorts | `0.0815` | `<= 0.040` | **RED** | Review emerging complaint themes for novel financial products/scams and schedule model refresh. |
| Maximum drop in monthly monitoring Macro-F1 relative to out-of-time test baseline | `0.1739` | `<= 0.040` | **RED** | Initiate out-of-cycle retraining and tighten human-review abstention floor. |


---

## 2. Data Provenance, Contracts & Zero-Leakage Temporal Design

- **Data Source:** Official CFPB Consumer Complaint Database (public narrative-bearing complaints only).
- **Retained Records:** 8200 complaints across 7 canonical product categories.
- **Data Quality Contracts Passed:** `True`

| Temporal Split | Date Range | Row Count | Role |
|---|---|---:|---|
| `train` | 2023-01-19 → 2024-06-30 | 3600 | Model Fitting |
| `calibration` | 2024-07-01 → 2024-12-31 | 1200 | Temperature Scaling & Conformal Quantile |
| `test` | 2025-01-01 → 2025-06-17 | 1200 | Unbiased Out-of-Time Benchmark |
| `monitor` | 2025-07-01 → 2026-05-29 | 2200 | Monthly Production Drift Replay |


---

## 3. Champion vs. Challenger Benchmark (Out-of-Time Test Split)

| Model | Family | Macro-F1 | Weighted-F1 | Accuracy | ECE (Before → After) | Conformal Cov. | Avg Set Size | Latency P50 (ms) | Est. Cost / 1k |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Hybrid Fusion (TF-IDF + MiniLM-L6-v2)** | Lexical + Semantic Ensemble | 0.6308 | 0.8454 | 0.8567 | 0.0715 → 0.0278 | 0.881 | 1.05 | 9.61 | $0.0030 |
| TF-IDF + Calibrated LinearSVC | Lexical Margin | 0.6303 | 0.8451 | 0.8575 | 0.0581 → 0.0339 | 0.888 | 1.06 | 9.51 | $0.0005 |
| TF-IDF + Logistic Regression (Baseline) | Lexical Linear | 0.6217 | 0.8086 | 0.7950 | 0.0611 → 0.0503 | 0.853 | 1.14 | 3.98 | $0.0005 |
| MiniLM-L6-v2 Embeddings + Logistic Regression | Semantic Linear | 0.5788 | 0.7816 | 0.7483 | 0.0496 → 0.0496 | 0.885 | 1.53 | 0.22 | $0.0030 |
| MiniLM-L6-v2 Embeddings + LightGBM | Semantic GBDT | 0.5707 | 0.8292 | 0.8442 | 0.1121 → 0.0321 | 0.867 | 1.06 | 1.44 | $0.0030 |


*Optional Zero-Shot LLM Challenger:* Skipped (`Set MODELGUARD_LLM_API_URL (OpenAI-compatible or Ollama) to run live LLM challenger benchmark.`).


### Per-Class Performance (Champion)

| Canonical Product | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Checking & Savings | 0.6667 | 0.8333 | 0.7407 | 36 |
| Consumer & Student Loans | 0.7333 | 0.5500 | 0.6286 | 40 |
| Credit Card | 0.5000 | 0.4571 | 0.4776 | 35 |
| Credit Reporting | 0.9006 | 0.9522 | 0.9257 | 942 |
| Debt Collection | 0.6027 | 0.4444 | 0.5116 | 99 |
| Money Transfers & P2P | 0.6000 | 0.1935 | 0.2927 | 31 |
| Mortgage | 0.9286 | 0.7647 | 0.8387 | 17 |


---

## 4. Calibration & Conformal Abstention Control

- **Temperature Scaling ($T$):** `0.7073` reduced out-of-time ECE from `0.0715` to `0.0278` (Brier score `0.2008`).
- **Split Conformal Guarantee ($\alpha = 0.1$):** Target marginal coverage `0.9` vs. empirical out-of-time coverage **`0.8808`** (average set size `1.0542`).
- **Selective Triage Benefit:** Routing `92.7%` of complaints automatically achieves **`88.85%`** accuracy, while deferring `7.3%` ambiguous/low-confidence cases (where top-1 accuracy is only `45.45%`) to human analysts.

---

## 5. Sub-Population Slice Disparity & Perturbation Stress Tests

- **Worst Slice Macro-F1 Gap:** `0.1343` (`Narrative Length: Short (<=60w)`) vs. overall test Macro-F1 `0.6308`.
- **Worst Invariance Perturbation Flip Rate:** `1.25%` (n=400).

| Stress Test | Flip Rate | Perturbed Macro-F1 | F1 Delta | Mean Max Prob Shift |
|---|---:|---:|---:|---:|
| Typo Injection (5% adjacent character swaps) | 0.50% | 0.5564 | +0.0058 | 0.0088 |
| Case & Punctuation Stripping | 1.25% | 0.5599 | +0.0092 | 0.0127 |
| CFPB Redaction Token Removal (XXXX stripped) | 1.25% | 0.5394 | -0.0112 | 0.0192 |
| Narrative Truncation (first 50% of words) | 7.00% | 0.5897 | +0.0390 | 0.0735 |


---

## 6. Temporal Production Drift Replay (11 Monthly Cohorts)

- **Reference Out-of-Time Macro-F1:** `0.6308`
- **Peak Feature PSI:** `0.5597`
- **Peak Semantic Embedding Centroid Shift:** `0.08149`
- **Peak Rolling Macro-F1 Degradation:** `0.1739`
- **Drift Alerts Triggered:** 10

### Top Emerging Complaint Themes (Monitor vs. Reference Growth)

| Emerging Theme | Dominant Product | Ref Share | Monitor Share | Growth (pp) | Status |
|---|---|---:|---:|---:|:---:|
| Bank / Card / Money | Checking & Savings | 11.82% | 21.59% | +9.77pp | **EMERGING** |
| Debt / Collection / Validation | Debt Collection | 6.57% | 12.86% | +6.30pp | **EMERGING** |
| Loan / Payment / Mortgage | Consumer & Student Loans | 9.08% | 14.73% | +5.64pp | **EMERGING** |
| Credit / Information / Reporting | Credit Reporting | 11.43% | 13.36% | +1.93pp | **EMERGING** |
| Accounts / Credit / Report | Credit Reporting | 9.67% | 9.32% | -0.35pp | **STABLE** |
| Late / Payment / Payments | Credit Reporting | 5.87% | 3.95% | -1.91pp | **DECLINING** |



---

## 7. v1 → v2 Remediation Proof (Adaptive Conformal Inference & Out-of-Cycle Rolling Retrain)

- **Adaptive Conformal Inference (ACI, $\gamma=0.15$):** Updating the conformal quantile online across monthly feedback windows recovered post-drift 2026 empirical coverage from **`59.9%`** (v1 static) to **`90.2%`** (v2 ACI, nominal `90%`).
- **Out-of-Cycle Rolling Retrain (`2024-07 → 2026-01`, evaluated on `2026-03 → 2026-05`, n=600):**
  - Macro-F1: `0.5733` → **`0.7158`** (`+0.1425`)
  - Accuracy: `52.33%` → **`74.50%`** (`+22.17pp`)
  - Conformal Coverage: `60.7%` → **`90.5%`**



---

## 8. Known Limitations & Responsible-AI Safeguards

1. **CFPB Selection Bias (Critical):** Per CFPB documentation, the Consumer Complaint Database is *not* a representative statistical sample of all U.S. consumer financial experiences. Outputs must never be presented as measuring population-level harm prevalence.
2. **Narrative Consent Bias:** Only complaints where consumers opted in to publish narratives are modeled; non-narrative complaints may exhibit different product distributions.
3. **Conformal Exchangeability Assumption:** Coverage guarantees hold strictly under exchangeability. Under sudden regulatory or product-mix shifts, rolling empirical coverage must be monitored and recalibrated.
4. **No PII Re-Identification:** ModelGuard uses strictly public CFPB fields and explicitly stress-tests removal of `XXXX` redaction markers to prevent spurious reliance on masking patterns.