import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { App } from "./App";
import type { ValidationBundle } from "./types";

const MOCK_BUNDLE: ValidationBundle = {
  generated_at: "2026-11-30 05:00 UTC",
  project: { name: "ModelGuard", version: "0.1.0", random_seed: 42 },
  preprocessing: {
    initial_rows: 1000,
    retained_rows: 950,
    retained_classes: ["Credit Reporting", "Debt Collection"],
    split_counts: { train: 400, calibration: 150, test: 150, monitor: 250 },
  },
  data_quality: {
    passed: true,
    total_rows: 950,
    class_distribution: { "Credit Reporting": 500, "Debt Collection": 450 },
    split_date_ranges: {
      train: { min: "2023-01-01", max: "2024-06-30", rows: "400" },
      calibration: { min: "2024-07-01", max: "2024-12-31", rows: "150" },
      test: { min: "2025-01-01", max: "2025-06-30", rows: "150" },
      monitor: { min: "2025-07-01", max: "2026-10-31", rows: "250" },
    },
    checks: [{ name: "required_schema", passed: true, detail: "OK" }],
  },
  modeling: {
    champion_name: "hybrid_fusion",
    champion_display_name: "Hybrid Fusion (TF-IDF + BGE-small)",
    baseline_macro_f1: 0.81,
    champion_macro_f1: 0.84,
    baseline_lift_macro_f1: 0.03,
    challengers: [
      {
        name: "hybrid_fusion",
        display_name: "Hybrid Fusion (TF-IDF + BGE-small)",
        family: "Lexical + Semantic Ensemble",
        status: "evaluated",
        macro_f1: 0.84,
        weighted_f1: 0.85,
        accuracy: 0.85,
        top2_accuracy: 0.96,
        ece_before: 0.06,
        ece_after: 0.02,
        brier_score: 0.21,
        nll: 0.45,
        temperature: 1.15,
        conformal_coverage: 0.905,
        conformal_avg_set_size: 1.18,
        abstention_rate: 0.16,
        auto_routed_accuracy: 0.93,
        latency_p50_ms: 4.2,
        latency_p95_ms: 6.5,
        train_seconds: 1.1,
        estimated_cost_per_1k_usd: 0.003,
        supports_exact_token_attribution: true,
      },
    ],
    optional_llm_challenger: {
      name: "llm_zeroshot",
      display_name: "Zero-Shot LLM (gpt-4o-mini)",
      family: "Generative LLM (Optional)",
      status: "skipped",
      reason: "Optional",
      estimated_cost_per_1k_usd: 0.45,
    },
    champion_per_class: [
      { product: "Credit Reporting", precision: 0.86, recall: 0.84, f1: 0.85, support: 80 },
      { product: "Debt Collection", precision: 0.82, recall: 0.84, f1: 0.83, support: 70 },
    ],
    champion_confusion_matrix: {
      labels: ["Credit Reporting", "Debt Collection"],
      matrix: [
        [67, 13],
        [11, 59],
      ],
    },
    champion_calibration: {
      temperature: 1.15,
      ece_before: 0.06,
      ece_after: 0.02,
      brier_score: 0.21,
      reliability_before: [
        { bin_low: 0.8, bin_high: 0.9, count: 40, mean_confidence: 0.85, empirical_accuracy: 0.78, gap: 0.07 },
      ],
      reliability_after: [
        { bin_low: 0.8, bin_high: 0.9, count: 40, mean_confidence: 0.84, empirical_accuracy: 0.83, gap: 0.01 },
      ],
    },
    champion_conformal: {
      alpha: 0.1,
      nominal_coverage: 0.9,
      q_hat: 0.88,
      confidence_floor: 0.55,
      empirical_coverage: 0.905,
      avg_set_size: 1.18,
      singleton_rate: 0.84,
      auto_route_rate: 0.84,
      abstention_rate: 0.16,
      overall_accuracy: 0.85,
      auto_routed_accuracy: 0.93,
      abstained_top1_accuracy: 0.52,
      selective_accuracy_curve: [
        { coverage_pct: 100, abstention_pct: 0, selective_accuracy: 0.85, min_confidence: 0.4 },
        { coverage_pct: 80, abstention_pct: 20, selective_accuracy: 0.92, min_confidence: 0.65 },
      ],
    },
    ood_threshold: 0.42,
  },
  slice_audit: {
    overall_macro_f1: 0.84,
    max_slice_f1_gap: 0.03,
    worst_slice: "Submission Channel: Phone",
    slices: [
      {
        dimension: "Submission Channel",
        slice_value: "Web",
        support: 120,
        macro_f1: 0.85,
        f1_gap_vs_overall: -0.01,
        accuracy: 0.86,
        ece: 0.02,
        conformal_coverage: 0.91,
        abstention_rate: 0.15,
      },
    ],
  },
  stress_test: {
    sample_size: 100,
    baseline_sample_macro_f1: 0.84,
    worst_invariance_flip_rate: 0.03,
    tests: [
      {
        test_key: "redaction_mask_removal",
        label: "CFPB Redaction Token Removal",
        sample_size: 100,
        flip_rate: 0.02,
        perturbed_macro_f1: 0.835,
        f1_delta: -0.005,
        mean_max_prob_shift: 0.01,
      },
    ],
  },
  drift: {
    reference_macro_f1: 0.84,
    months_monitored: 1,
    max_feature_psi: 0.05,
    max_embedding_drift: 0.012,
    max_f1_degradation: 0.01,
    monthly_series: [
      {
        year_month: "2025-07",
        count: 250,
        macro_f1: 0.83,
        f1_delta_vs_ref: -0.01,
        conformal_coverage: 0.9,
        abstention_rate: 0.17,
        ood_rate: 0.01,
        mean_confidence: 0.82,
        psi_word_count: 0.05,
        psi_redaction: 0.02,
        psi_channel: 0.01,
        max_feature_psi: 0.05,
        embedding_centroid_shift: 0.012,
        embedding_mmd_sq: 0.004,
        prediction_js_div: 0.002,
        label_js_div: 0.003,
        status: "GREEN",
      },
    ],
    alerts: [],
  },
  topics: [
    {
      topic_id: 0,
      label: "Identity / Bureau / Inquiry",
      dominant_product: "Credit Reporting",
      keywords: ["identity", "bureau", "inquiry"],
      total_docs: 140,
      reference_share_pct: 12.0,
      monitor_share_pct: 16.5,
      growth_pp: 4.5,
      relative_growth_pct: 37.5,
      status: "EMERGING",
      representative_snippet: "Unauthorized inquiries appeared on my credit report.",
    },
  ],
  governance: {
    policy_version: "1.0.0",
    framework: "SR 11-7",
    overall_rating: "GREEN",
    decision: "APPROVED_FOR_PRODUCTION",
    summary: "All controls satisfied.",
    counts: { GREEN: 9, AMBER: 0, RED: 0 },
    gates: [
      {
        gate_id: "out_of_time_macro_f1",
        description: "Champion out-of-time Macro-F1",
        direction: "higher_is_better",
        observed: 0.84,
        threshold_target: ">= 0.720",
        triggered_band: ">= 0.720",
        status: "GREEN",
        remediation: "Control satisfied.",
      },
    ],
  },
  reports_markdown: {
    validation_report: "# Validation Report\nAll checks passed.",
    model_card: "# Model Card\nCFPB selection bias applies.",
  },
};

describe("ModelGuard Console", () => {
  it("renders scorecard and navigates across all governance tabs", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        json: async () => MOCK_BUNDLE,
      })
    );

    render(<App />);

    await waitFor(() => {
      expect(screen.getByText(/APPROVED FOR PRODUCTION/i)).toBeInTheDocument();
    });

    expect(screen.getByText(/Hybrid Fusion \(TF-IDF \+ BGE-small\)/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Audit Your Own Data \(CSV\)/i }));
    expect(screen.getByText(/Bring-Your-Own-Data SR 11-7 Validation Workbench/i)).toBeInTheDocument();
    expect(screen.getByText(/BYO Audit Verdict/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Live Triage Sandbox/i }));
    expect(screen.getByText(/Live Complaint Triage/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Drift & ACI Recovery/i }));
    expect(screen.getByText(/Emerging Complaint Themes/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Slice Audit & Model Card/i }));
    expect(screen.getByText(/CFPB Representativeness & Ethics Disclosure/i)).toBeInTheDocument();
  });
});
