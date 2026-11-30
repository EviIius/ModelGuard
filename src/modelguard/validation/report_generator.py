"""Automated SR 11-7 Model Validation Report, Model Card, and JSON validation bundle generator."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jinja2 import Template

VALIDATION_REPORT_TEMPLATE = Template(
    r"""# ModelGuard — SR 11-7 Model Validation Report

**Generated (UTC):** {{ generated_at }}
**Champion Model:** {{ modeling.champion_display_name }} (`{{ modeling.champion_name }}`)
**Governance Framework:** {{ governance.framework }} (v{{ governance.policy_version }})
**Overall Validation Decision:** **{{ governance.decision }} ({{ governance.overall_rating }})**

> {{ governance.summary }}

---

## 1. Executive Summary & Governance Scorecard

| Control Gate | Observed | Green Target | Status | Action / Remediation |
|---|---:|---:|:---:|---|
{% for g in governance.gates -%}
| {{ g.description }} | `{{ "%.4f"|format(g.observed) }}` | `{{ g.threshold_target }}` | **{{ g.status }}** | {{ g.remediation }} |
{% endfor %}

---

## 2. Data Provenance, Contracts & Zero-Leakage Temporal Design

- **Data Source:** Official CFPB Consumer Complaint Database (public narrative-bearing complaints only).
- **Retained Records:** {{ preprocessing.retained_rows }} complaints across {{ preprocessing.retained_classes|length }} canonical product categories.
- **Data Quality Contracts Passed:** `{{ data_quality.passed }}`

| Temporal Split | Date Range | Row Count | Role |
|---|---|---:|---|
{% for split_name, info in data_quality.split_date_ranges.items() -%}
| `{{ split_name }}` | {{ info.min }} → {{ info.max }} | {{ info.rows }} | {% if split_name == 'train' %}Model Fitting{% elif split_name == 'calibration' %}Temperature Scaling & Conformal Quantile{% elif split_name == 'test' %}Unbiased Out-of-Time Benchmark{% else %}Monthly Production Drift Replay{% endif %} |
{% endfor %}

---

## 3. Champion vs. Challenger Benchmark (Out-of-Time Test Split)

| Model | Family | Macro-F1 | Weighted-F1 | Accuracy | ECE (Before → After) | Conformal Cov. | Avg Set Size | Latency P50 (ms) | Est. Cost / 1k |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{% for c in modeling.challengers -%}
| {{ "**" + c.display_name + "**" if c.name == modeling.champion_name else c.display_name }} | {{ c.family }} | {{ "%.4f"|format(c.macro_f1) }} | {{ "%.4f"|format(c.weighted_f1) }} | {{ "%.4f"|format(c.accuracy) }} | {{ "%.4f"|format(c.ece_before) }} → {{ "%.4f"|format(c.ece_after) }} | {{ "%.3f"|format(c.conformal_coverage) }} | {{ "%.2f"|format(c.conformal_avg_set_size) }} | {{ "%.2f"|format(c.latency_p50_ms) }} | ${{ "%.4f"|format(c.estimated_cost_per_1k_usd) }} |
{% endfor %}

{% if modeling.optional_llm_challenger.status == "evaluated" -%}
*Optional Zero-Shot LLM Challenger ({{ modeling.optional_llm_challenger.display_name }}, n={{ modeling.optional_llm_challenger.sample_size }}):* Macro-F1 `{{ modeling.optional_llm_challenger.macro_f1 }}`, Latency P50 `{{ modeling.optional_llm_challenger.latency_p50_ms }}ms`, Est. Cost/1k `${{ modeling.optional_llm_challenger.estimated_cost_per_1k_usd }}`.
{% else -%}
*Optional Zero-Shot LLM Challenger:* Skipped (`{{ modeling.optional_llm_challenger.reason }}`).
{% endif %}

### Per-Class Performance (Champion)

| Canonical Product | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
{% for p in modeling.champion_per_class -%}
| {{ p.product }} | {{ "%.4f"|format(p.precision) }} | {{ "%.4f"|format(p.recall) }} | {{ "%.4f"|format(p.f1) }} | {{ p.support }} |
{% endfor %}

---

## 4. Calibration & Conformal Abstention Control

- **Temperature Scaling ($T$):** `{{ modeling.champion_calibration.temperature }}` reduced out-of-time ECE from `{{ modeling.champion_calibration.ece_before }}` to `{{ modeling.champion_calibration.ece_after }}` (Brier score `{{ modeling.champion_calibration.brier_score }}`).
- **Split Conformal Guarantee ($\alpha = {{ modeling.champion_conformal.alpha }}$):** Target marginal coverage `{{ modeling.champion_conformal.nominal_coverage }}` vs. empirical out-of-time coverage **`{{ modeling.champion_conformal.empirical_coverage }}`** (average set size `{{ modeling.champion_conformal.avg_set_size }}`).
- **Selective Triage Benefit:** Routing `{{ "%.1f"|format(modeling.champion_conformal.auto_route_rate * 100) }}%` of complaints automatically achieves **`{{ "%.2f"|format((modeling.champion_conformal.auto_routed_accuracy or 0) * 100) }}%`** accuracy, while deferring `{{ "%.1f"|format(modeling.champion_conformal.abstention_rate * 100) }}%` ambiguous/low-confidence cases (where top-1 accuracy is only `{{ "%.2f"|format((modeling.champion_conformal.abstained_top1_accuracy or 0) * 100) }}%`) to human analysts.

---

## 5. Sub-Population Slice Disparity & Perturbation Stress Tests

- **Worst Slice Macro-F1 Gap:** `{{ slice_audit.max_slice_f1_gap }}` (`{{ slice_audit.worst_slice }}`) vs. overall test Macro-F1 `{{ slice_audit.overall_macro_f1 }}`.
- **Worst Invariance Perturbation Flip Rate:** `{{ "%.2f"|format(stress_test.worst_invariance_flip_rate * 100) }}%` (n={{ stress_test.sample_size }}).

| Stress Test | Flip Rate | Perturbed Macro-F1 | F1 Delta | Mean Max Prob Shift |
|---|---:|---:|---:|---:|
{% for t in stress_test.tests -%}
| {{ t.label }} | {{ "%.2f"|format(t.flip_rate * 100) }}% | {{ "%.4f"|format(t.perturbed_macro_f1) }} | {{ "%+.4f"|format(t.f1_delta) }} | {{ "%.4f"|format(t.mean_max_prob_shift) }} |
{% endfor %}

---

## 6. Temporal Production Drift Replay ({{ drift.months_monitored }} Monthly Cohorts)

- **Reference Out-of-Time Macro-F1:** `{{ drift.reference_macro_f1 }}`
- **Peak Feature PSI:** `{{ drift.max_feature_psi }}`
- **Peak Semantic Embedding Centroid Shift:** `{{ drift.max_embedding_drift }}`
- **Peak Rolling Macro-F1 Degradation:** `{{ drift.max_f1_degradation }}`
- **Drift Alerts Triggered:** {{ drift.alerts|length }}

### Top Emerging Complaint Themes (Monitor vs. Reference Growth)

| Emerging Theme | Dominant Product | Ref Share | Monitor Share | Growth (pp) | Status |
|---|---|---:|---:|---:|:---:|
{% for topic in topics[:6] -%}
| {{ topic.label }} | {{ topic.dominant_product }} | {{ topic.reference_share_pct }}% | {{ topic.monitor_share_pct }}% | {{ "%+.2f"|format(topic.growth_pp) }}pp | **{{ topic.status }}** |
{% endfor %}

{% if remediation %}
---

## 7. v1 → v2 Remediation Proof (Adaptive Conformal Inference & Out-of-Cycle Rolling Retrain)

- **Adaptive Conformal Inference (ACI, $\gamma={{ remediation.aci.gamma }}$):** Updating the conformal quantile online across monthly feedback windows recovered post-drift 2026 empirical coverage from **`{{ "%.1f"|format(remediation.aci.post_drift_2026_v1_coverage * 100) }}%`** (v1 static) to **`{{ "%.1f"|format(remediation.aci.post_drift_2026_v2_coverage * 100) }}%`** (v2 ACI, nominal `{{ "%.0f"|format(remediation.aci.nominal_coverage * 100) }}%`).
{% if remediation.rolling_retrain.status == "evaluated" -%}
- **Out-of-Cycle Rolling Retrain (`{{ remediation.rolling_retrain.retrain_window }}`, evaluated on `{{ remediation.rolling_retrain.holdout_window }}`, n={{ remediation.rolling_retrain.holdout_rows }}):**
  - Macro-F1: `{{ remediation.rolling_retrain.v1_macro_f1 }}` → **`{{ remediation.rolling_retrain.v2_macro_f1 }}`** (`{{ "%+.4f"|format(remediation.rolling_retrain.macro_f1_lift) }}`)
  - Accuracy: `{{ "%.2f"|format(remediation.rolling_retrain.v1_accuracy * 100) }}%` → **`{{ "%.2f"|format(remediation.rolling_retrain.v2_accuracy * 100) }}%`** (`{{ "%+.2f"|format(remediation.rolling_retrain.accuracy_lift * 100) }}pp`)
  - Conformal Coverage: `{{ "%.1f"|format(remediation.rolling_retrain.v1_conformal_coverage * 100) }}%` → **`{{ "%.1f"|format(remediation.rolling_retrain.v2_conformal_coverage * 100) }}%`**
{% endif %}
{% endif %}

---

## 8. Known Limitations & Responsible-AI Safeguards

1. **CFPB Selection Bias (Critical):** Per CFPB documentation, the Consumer Complaint Database is *not* a representative statistical sample of all U.S. consumer financial experiences. Outputs must never be presented as measuring population-level harm prevalence.
2. **Narrative Consent Bias:** Only complaints where consumers opted in to publish narratives are modeled; non-narrative complaints may exhibit different product distributions.
3. **Conformal Exchangeability Assumption:** Coverage guarantees hold strictly under exchangeability. Under sudden regulatory or product-mix shifts, rolling empirical coverage must be monitored and recalibrated.
4. **No PII Re-Identification:** ModelGuard uses strictly public CFPB fields and explicitly stress-tests removal of `XXXX` redaction markers to prevent spurious reliance on masking patterns.
"""
)

MODEL_CARD_TEMPLATE = Template(
    r"""# Model Card — ModelGuard Financial Complaint Triage Classifier

## Model Details
- **Model Name:** {{ modeling.champion_display_name }} (`{{ modeling.champion_name }}`)
- **Version:** {{ project.version }}
- **Generated (UTC):** {{ generated_at }}
- **Governance Status:** **{{ governance.decision }} ({{ governance.overall_rating }})**
- **Task:** Multi-class consumer financial complaint routing across {{ preprocessing.retained_classes|length }} canonical product categories with conformal abstention and OOD gating.

## Intended Use
- **Primary Use:** Assist financial-services complaint intake & compliance teams by routing clear narratives automatically while escalating ambiguous, low-confidence, or out-of-distribution narratives to human specialists.
- **Out-of-Scope Uses:**
  - Measuring market-wide incidence of consumer harm (CFPB complaints are self-selected).
  - Automated adverse credit, underwriting, or legal determinations without human review.
  - Attributing fault or regulatory violations to named institutions.

## Evaluation Summary (Strict Out-of-Time Test Split)
- **Macro-F1:** `{{ modeling.champion_macro_f1 }}` (Baseline TF-IDF LogReg: `{{ modeling.baseline_macro_f1 }}`, Lift: `{{ "%+.4f"|format(modeling.baseline_lift_macro_f1) }}`)
- **Post-Calibration ECE:** `{{ modeling.champion_calibration.ece_after }}` (reduced from `{{ modeling.champion_calibration.ece_before }}`)
- **Conformal Coverage ($\alpha={{ modeling.champion_conformal.alpha }}$):** `{{ modeling.champion_conformal.empirical_coverage }}` (target `{{ modeling.champion_conformal.nominal_coverage }}`)
- **Auto-Routed Accuracy:** `{{ "%.2f"|format((modeling.champion_conformal.auto_routed_accuracy or 0) * 100) }}%` across `{{ "%.1f"|format(modeling.champion_conformal.auto_route_rate * 100) }}%` of volume (`{{ "%.1f"|format(modeling.champion_conformal.abstention_rate * 100) }}%` escalated to human review)

## Where This System Should NOT Be Trusted
1. **Multi-Product Narratives:** Complaints spanning overlapping products (e.g., a debt collector reporting an unauthorized credit card on a credit report) legitimately belong to multiple categories; rely on the conformal prediction set rather than forcing a single hard label.
2. **Novel / Emerging Financial Products:** New scam vectors, fintech instruments, or post-cutoff policy shifts trigger elevated semantic OOD distance (`> {{ modeling.ood_threshold }}`) and must be reviewed by analysts until recalibrated.
3. **Underperforming Operational Slices:** The worst-performing observed slice was **{{ slice_audit.worst_slice }}** (Macro-F1 gap `{{ slice_audit.max_slice_f1_gap }}`). Apply lower auto-routing confidence tolerance or mandatory QA sampling on sparse channels and very short narratives.
4. **Non-English or Severely Truncated Narratives:** Training data consists primarily of English-language narratives of at least 40 characters; accuracy degrades noticeably under heavy truncation (`50%` truncation stress test F1 delta: `{{ stress_test.tests[-1].f1_delta }}`).

## Data Privacy & Ethics
- Trained exclusively on publicly released CFPB Consumer Complaint Database fields.
- Zero attempts at consumer re-identification; redaction-token removal stress tests verify the classifier does not rely heavily on CFPB `XXXX` redaction artifacts (flip rate: `{{ "%.2f"|format(stress_test.tests[2].flip_rate * 100) }}%`).
"""
)


def generate_validation_artifacts(
    bundle_payload: dict[str, Any],
    reports_dir: str | Path,
    validation_bundle_path: str | Path,
    frontend_bundle_path: str | Path | None = None,
) -> dict[str, Path]:
    """Write validation_report.md, model_card.md, and JSON bundle (plus frontend snapshot copy)."""
    generated_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    payload = {**bundle_payload, "generated_at": generated_at}

    validation_md = VALIDATION_REPORT_TEMPLATE.render(**payload)
    model_card_md = MODEL_CARD_TEMPLATE.render(**payload)
    payload["reports_markdown"] = {
        "validation_report": validation_md,
        "model_card": model_card_md,
    }

    r_dir = Path(reports_dir)
    r_dir.mkdir(parents=True, exist_ok=True)
    val_report_path = r_dir / "validation_report.md"
    card_path = r_dir / "model_card.md"
    val_report_path.write_text(validation_md, encoding="utf-8")
    card_path.write_text(model_card_md, encoding="utf-8")

    b_path = Path(validation_bundle_path)
    b_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2)
    b_path.write_text(serialized, encoding="utf-8")

    written: dict[str, Path] = {
        "validation_report": val_report_path,
        "model_card": card_path,
        "validation_bundle": b_path,
    }
    if frontend_bundle_path is not None:
        f_path = Path(frontend_bundle_path)
        f_path.parent.mkdir(parents=True, exist_ok=True)
        f_path.write_text(serialized, encoding="utf-8")
        written["frontend_bundle"] = f_path

    return written
