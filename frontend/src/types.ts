export type GovernanceRating = "GREEN" | "AMBER" | "RED";

export interface GateResult {
  gate_id: string;
  description: string;
  direction: "higher_is_better" | "lower_is_better";
  observed: number;
  threshold_target: string;
  triggered_band: string;
  status: GovernanceRating;
  remediation: string;
}

export interface GovernanceSummary {
  policy_version: string;
  framework: string;
  overall_rating: GovernanceRating;
  decision: string;
  summary: string;
  counts: Record<GovernanceRating, number>;
  gates: GateResult[];
}

export interface ChallengerRow {
  name: string;
  display_name: string;
  family: string;
  status: string;
  macro_f1: number;
  weighted_f1: number;
  accuracy: number;
  top2_accuracy: number;
  ece_before: number;
  ece_after: number;
  brier_score: number;
  nll: number;
  temperature: number;
  conformal_coverage: number;
  conformal_avg_set_size: number;
  abstention_rate: number;
  auto_routed_accuracy: number | null;
  latency_p50_ms: number;
  latency_p95_ms: number;
  train_seconds: number;
  estimated_cost_per_1k_usd: number;
  supports_exact_token_attribution: boolean;
}

export interface ReliabilityBin {
  bin_low: number;
  bin_high: number;
  count: number;
  mean_confidence: number | null;
  empirical_accuracy: number | null;
  gap: number | null;
}

export interface SelectivePoint {
  coverage_pct: number;
  abstention_pct: number;
  selective_accuracy: number;
  min_confidence: number;
}

export interface PerClassRow {
  product: string;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface SliceRow {
  dimension: string;
  slice_value: string;
  support: number;
  macro_f1: number;
  f1_gap_vs_overall: number;
  accuracy: number;
  ece: number;
  conformal_coverage: number;
  abstention_rate: number;
}

export interface StressTestRow {
  test_key: string;
  label: string;
  sample_size: number;
  flip_rate: number;
  perturbed_macro_f1: number;
  f1_delta: number;
  mean_max_prob_shift: number;
}

export interface MonthlyDriftRow {
  year_month: string;
  count: number;
  macro_f1: number;
  f1_delta_vs_ref: number;
  conformal_coverage: number;
  abstention_rate: number;
  ood_rate: number;
  mean_confidence: number;
  psi_word_count: number;
  psi_redaction: number;
  psi_channel: number;
  max_feature_psi: number;
  embedding_centroid_shift: number;
  embedding_mmd_sq: number;
  prediction_js_div: number;
  label_js_div: number;
  status: GovernanceRating;
}

export interface DriftAlert {
  year_month: string;
  severity: GovernanceRating;
  summary: string;
}

export interface EmergingTopic {
  topic_id: number;
  label: string;
  dominant_product: string;
  keywords: string[];
  total_docs: number;
  reference_share_pct: number;
  monitor_share_pct: number;
  growth_pp: number;
  relative_growth_pct: number;
  status: "EMERGING" | "STABLE" | "DECLINING";
  representative_snippet: string;
}

export interface RemediationSummary {
  aci: {
    nominal_coverage: number;
    gamma: number;
    overall_v1_static_coverage: number;
    overall_v2_aci_coverage: number;
    post_drift_2026_v1_coverage: number;
    post_drift_2026_v2_coverage: number;
    v1_avg_set_size: number;
    v2_avg_set_size: number;
    monthly_series: {
      year_month: string;
      count: number;
      v1_static_coverage: number;
      v2_aci_coverage: number;
      v1_avg_set_size: number;
      v2_avg_set_size: number;
      aci_alpha_t: number;
    }[];
  };
  rolling_retrain: {
    status: string;
    retrain_window?: string;
    recalibration_window?: string;
    holdout_window?: string;
    holdout_rows?: number;
    v1_macro_f1?: number;
    v2_macro_f1?: number;
    macro_f1_lift?: number;
    v1_accuracy?: number;
    v2_accuracy?: number;
    accuracy_lift?: number;
    v1_ece?: number;
    v2_ece?: number;
    v1_conformal_coverage?: number;
    v2_conformal_coverage?: number;
    per_class_lift?: {
      product: string;
      v1_f1: number;
      v2_f1: number;
      delta: number;
      support: number;
    }[];
  };
  roi_curve: {
    threshold: number;
    auto_route_rate: number;
    abstention_rate: number;
    auto_error_rate: number;
    default_cost_per_doc: number;
  }[];
}

export interface ValidationBundle {
  generated_at: string;
  project: {
    name: string;
    version: string;
    random_seed: number;
  };
  preprocessing: {
    initial_rows: number;
    retained_rows: number;
    retained_classes: string[];
    split_counts: Record<string, number>;
  };
  data_quality: {
    passed: boolean;
    total_rows: number;
    class_distribution: Record<string, number>;
    split_date_ranges: Record<string, { min: string; max: string; rows: string }>;
    checks: { name: string; passed: boolean; detail: string }[];
  };
  modeling: {
    champion_name: string;
    champion_display_name: string;
    baseline_macro_f1: number;
    champion_macro_f1: number;
    baseline_lift_macro_f1: number;
    challengers: ChallengerRow[];
    optional_llm_challenger: {
      name: string;
      display_name: string;
      family: string;
      status: string;
      reason?: string;
      macro_f1?: number;
      latency_p50_ms?: number;
      estimated_cost_per_1k_usd?: number;
    };
    champion_per_class: PerClassRow[];
    champion_confusion_matrix: {
      labels: string[];
      matrix: number[][];
    };
    champion_calibration: {
      temperature: number;
      ece_before: number;
      ece_after: number;
      brier_score: number;
      reliability_before: ReliabilityBin[];
      reliability_after: ReliabilityBin[];
    };
    champion_conformal: {
      alpha: number;
      nominal_coverage: number;
      q_hat: number;
      confidence_floor: number;
      empirical_coverage: number;
      avg_set_size: number;
      singleton_rate: number;
      auto_route_rate: number;
      abstention_rate: number;
      overall_accuracy: number;
      auto_routed_accuracy: number | null;
      abstained_top1_accuracy: number | null;
      selective_accuracy_curve: SelectivePoint[];
    };
    ood_threshold: number;
  };
  slice_audit: {
    overall_macro_f1: number;
    max_slice_f1_gap: number;
    worst_slice: string;
    slices: SliceRow[];
  };
  stress_test: {
    sample_size: number;
    baseline_sample_macro_f1: number;
    worst_invariance_flip_rate: number;
    tests: StressTestRow[];
  };
  drift: {
    reference_macro_f1: number;
    months_monitored: number;
    max_feature_psi: number;
    max_embedding_drift: number;
    max_f1_degradation: number;
    monthly_series: MonthlyDriftRow[];
    alerts: DriftAlert[];
  };
  topics: EmergingTopic[];
  remediation?: RemediationSummary;
  governance: GovernanceSummary;
  reports_markdown?: {
    validation_report: string;
    model_card: string;
  };
}

export interface PredictResponse {
  champion_model: string;
  predicted_product: string;
  confidence: number;
  routing_decision: "AUTO_ROUTE" | "ABSTAIN_HUMAN_REVIEW";
  routing_reasons: string[];
  conformal_alpha: number;
  conformal_prediction_set: string[];
  probabilities: {
    product: string;
    probability: number;
    in_conformal_set: boolean;
  }[];
  ood_assessment: {
    cosine_distance: number;
    threshold: number;
    calibration_percentile: number;
    is_ood: boolean;
  };
  explanation_method: string;
  top_terms: {
    term: string;
    weight: number;
    direction: "supporting" | "opposing";
  }[];
  highlight_spans: {
    start: number;
    end: number;
    text: string;
    term: string;
    weight: number;
    direction: "supporting" | "opposing";
  }[];
  nearest_theme: {
    topic_id: number;
    label: string;
    keywords: string[];
    similarity: number;
  } | null;
  latency_ms: number;
}
