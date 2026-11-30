import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ValidationBundle } from "../types";

interface Props {
  bundle: ValidationBundle;
}

export function AuditTab({ bundle }: Props) {
  const { slice_audit, stress_test, reports_markdown } = bundle;
  const dimensions = Array.from(new Set(slice_audit.slices.map((s) => s.dimension)));
  const [selectedDim, setSelectedDim] = useState<string>(dimensions[0] ?? "Submission Channel");
  const [activeReport, setActiveReport] = useState<"model_card" | "validation_report">("model_card");

  const filteredSlices = slice_audit.slices.filter((s) => s.dimension === selectedDim);

  return (
    <div className="section-stack">
      <div className="callout-ethics">
        <strong>CFPB Representativeness & Ethics Disclosure:</strong> Per the Consumer Financial
        Protection Bureau, the Consumer Complaint Database is <em>not</em> a representative
        statistical sample of all consumer financial experiences. ModelGuard must only be used as an
        assisted complaint triage &amp; governance control tool — never to estimate population-level
        consumer harm prevalence.
      </div>

      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Sub-Population Slice Disparity Audit</h2>
            <p className="panel-desc">
              Worst observed slice gap: <strong>{slice_audit.worst_slice}</strong> (
              {slice_audit.max_slice_f1_gap.toFixed(4)} below overall Macro-F1{" "}
              {slice_audit.overall_macro_f1.toFixed(4)}).
            </p>
          </div>
          <div className="preset-row" style={{ marginBottom: 0 }}>
            {dimensions.map((dim) => (
              <button
                key={dim}
                type="button"
                className={`btn-secondary ${selectedDim === dim ? "active-filter" : ""}`}
                onClick={() => setSelectedDim(dim)}
              >
                {dim}
              </button>
            ))}
          </div>
        </div>

        <div className="two-col" style={{ alignItems: "center" }}>
          <div style={{ width: "100%", height: 250 }}>
            <ResponsiveContainer>
              <BarChart data={filteredSlices} margin={{ top: 10, right: 20, left: 0, bottom: 25 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2dfd5" />
                <XAxis dataKey="slice_value" tick={{ fontSize: 11 }} interval={0} angle={-12} textAnchor="end" />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                <Tooltip />
                <ReferenceLine
                  y={slice_audit.overall_macro_f1}
                  stroke="#9a5204"
                  strokeDasharray="4 4"
                  label={{ value: "Overall F1", fontSize: 11, fill: "#9a5204" }}
                />
                <Bar
                  dataKey="macro_f1"
                  name="Slice Macro-F1"
                  fill="#0f5c58"
                  radius={[4, 4, 0, 0]}
                  isAnimationActive={false}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Slice</th>
                  <th className="num">Support</th>
                  <th className="num">Macro-F1</th>
                  <th className="num">Gap</th>
                  <th className="num">Coverage</th>
                  <th className="num">Abstain</th>
                </tr>
              </thead>
              <tbody>
                {filteredSlices.map((s) => (
                  <tr key={s.slice_value}>
                    <td>{s.slice_value}</td>
                    <td className="num">{s.support}</td>
                    <td className="num">{s.macro_f1.toFixed(4)}</td>
                    <td className="num">
                      <span
                        className={`pill ${
                          s.f1_gap_vs_overall > 0.14
                            ? "RED"
                            : s.f1_gap_vs_overall > 0.08
                              ? "AMBER"
                              : "GREEN"
                        }`}
                      >
                        {s.f1_gap_vs_overall > 0 ? `-${s.f1_gap_vs_overall.toFixed(3)}` : `+${Math.abs(s.f1_gap_vs_overall).toFixed(3)}`}
                      </span>
                    </td>
                    <td className="num">{(s.conformal_coverage * 100).toFixed(1)}%</td>
                    <td className="num">{(s.abstention_rate * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Perturbation &amp; Robustness Stress Tests</h2>
            <p className="panel-desc">
              Evaluated on n = {stress_test.sample_size} out-of-time complaints (baseline Macro-F1{" "}
              {stress_test.baseline_sample_macro_f1.toFixed(4)}). Directly verifies low dependence on
              CFPB <code>XXXX</code> redaction markers.
            </p>
          </div>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Stress Scenario</th>
                <th className="num">Prediction Flip Rate</th>
                <th className="num">Perturbed Macro-F1</th>
                <th className="num">F1 Delta</th>
                <th className="num">Mean Max Prob Shift</th>
              </tr>
            </thead>
            <tbody>
              {stress_test.tests.map((t) => (
                <tr key={t.test_key}>
                  <td>{t.label}</td>
                  <td className="num">
                    <span
                      className={`pill ${
                        t.flip_rate <= 0.08 ? "GREEN" : t.flip_rate <= 0.15 ? "AMBER" : "RED"
                      }`}
                    >
                      {(t.flip_rate * 100).toFixed(2)}%
                    </span>
                  </td>
                  <td className="num">{t.perturbed_macro_f1.toFixed(4)}</td>
                  <td className="num">
                    {t.f1_delta >= 0 ? "+" : ""}
                    {t.f1_delta.toFixed(4)}
                  </td>
                  <td className="num">{t.mean_max_prob_shift.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {reports_markdown && (
        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Auto-Generated Governance Documentation</h2>
              <p className="panel-desc">
                Synchronized Markdown artifacts emitted automatically on every pipeline run.
              </p>
            </div>
            <div className="preset-row" style={{ marginBottom: 0 }}>
              <button
                type="button"
                className={`btn-secondary ${activeReport === "model_card" ? "active-filter" : ""}`}
                onClick={() => setActiveReport("model_card")}
              >
                Model Card &amp; Limitations
              </button>
              <button
                type="button"
                className={`btn-secondary ${activeReport === "validation_report" ? "active-filter" : ""}`}
                onClick={() => setActiveReport("validation_report")}
              >
                SR 11-7 Validation Report
              </button>
            </div>
          </div>
          <pre className="report-pre">
            {activeReport === "model_card"
              ? reports_markdown.model_card
              : reports_markdown.validation_report}
          </pre>
        </section>
      )}
    </div>
  );
}
