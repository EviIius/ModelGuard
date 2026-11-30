# Model Card — ModelGuard Financial Complaint Triage Classifier

## Model Details
- **Model Name:** Hybrid Fusion (TF-IDF + MiniLM-L6-v2) (`hybrid_fusion`)
- **Version:** 0.1.0
- **Generated (UTC):** 2026-11-30 05:18 UTC
- **Governance Status:** **REJECTED_REMEDIATION_REQUIRED (RED)**
- **Task:** Multi-class consumer financial complaint routing across 7 canonical product categories with conformal abstention and OOD gating.

## Intended Use
- **Primary Use:** Assist financial-services complaint intake & compliance teams by routing clear narratives automatically while escalating ambiguous, low-confidence, or out-of-distribution narratives to human specialists.
- **Out-of-Scope Uses:**
  - Measuring market-wide incidence of consumer harm (CFPB complaints are self-selected).
  - Automated adverse credit, underwriting, or legal determinations without human review.
  - Attributing fault or regulatory violations to named institutions.

## Evaluation Summary (Strict Out-of-Time Test Split)
- **Macro-F1:** `0.6308` (Baseline TF-IDF LogReg: `0.6217`, Lift: `+0.0091`)
- **Post-Calibration ECE:** `0.0278` (reduced from `0.0715`)
- **Conformal Coverage ($\alpha=0.1$):** `0.8808` (target `0.9`)
- **Auto-Routed Accuracy:** `88.85%` across `92.7%` of volume (`7.3%` escalated to human review)

## Where This System Should NOT Be Trusted
1. **Multi-Product Narratives:** Complaints spanning overlapping products (e.g., a debt collector reporting an unauthorized credit card on a credit report) legitimately belong to multiple categories; rely on the conformal prediction set rather than forcing a single hard label.
2. **Novel / Emerging Financial Products:** New scam vectors, fintech instruments, or post-cutoff policy shifts trigger elevated semantic OOD distance (`> 0.6308`) and must be reviewed by analysts until recalibrated.
3. **Underperforming Operational Slices:** The worst-performing observed slice was **Narrative Length: Short (<=60w)** (Macro-F1 gap `0.1343`). Apply lower auto-routing confidence tolerance or mandatory QA sampling on sparse channels and very short narratives.
4. **Non-English or Severely Truncated Narratives:** Training data consists primarily of English-language narratives of at least 40 characters; accuracy degrades noticeably under heavy truncation (`50%` truncation stress test F1 delta: `0.039`).

## Data Privacy & Ethics
- Trained exclusively on publicly released CFPB Consumer Complaint Database fields.
- Zero attempts at consumer re-identification; redaction-token removal stress tests verify the classifier does not rely heavily on CFPB `XXXX` redaction artifacts (flip rate: `1.25%`).