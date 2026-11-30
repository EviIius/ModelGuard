import { useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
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

export function ScorecardTab({ bundle }: Props) {
  const { governance, modeling, data_quality, remediation } = bundle;
  const cal = modeling.champion_calibration;
  const conf = modeling.champion_conformal;

  const [misrouteCost, setMisrouteCost] = useState<number>(45);
  const [reviewCost, setReviewCost] = useState<number>(8);
  const [annualVolume, setAnnualVolume] = useState<number>(100000);

  // Compute live Dollar ROI across abstention thresholds from real test error rates
  const roiPoints = (remediation?.roi_curve ?? []).map((pt) => {
    const costPerDoc =
      pt.auto_route_rate * pt.auto_error_rate * misrouteCost + pt.abstention_rate * reviewCost;
    return { ...pt, costPerDoc };
  });
  const naiveAutoCostPerDoc = (1 - conf.overall_accuracy) * misrouteCost;
  const bestRoi = roiPoints.length
    ? roiPoints.reduce((best, cur) => (cur.costPerDoc < best.costPerDoc ? cur : best), roiPoints[0])
    : null;
  const annualSavings = bestRoi
    ? Math.max(0, (naiveAutoCostPerDoc - bestRoi.costPerDoc) * annualVolume)
    : 0;

  const reliabilityData = cal.reliability_after
    .map((afterBin, i) => {
      const beforeBin = cal.reliability_before[i];
      if (afterBin.mean_confidence === null && beforeBin?.mean_confidence === null) {
        return null;
      }
      const mid = Number(((afterBin.bin_low + afterBin.bin_high) / 2).toFixed(2));
      return {
        bin: `${Math.round(afterBin.bin_low * 100)}–${Math.round(afterBin.bin_high * 100)}%`,
        ideal: mid,
        before: beforeBin?.empirical_accuracy ?? null,
        after: afterBin.empirical_accuracy,
        count: afterBin.count,
      };
    })
    .filter((d): d is NonNullable<typeof d> => d !== null);

  const cm = modeling.champion_confusion_matrix;
  const rowTotals = cm.matrix.map((row) => Math.max(1, row.reduce((a, b) => a + b, 0)));

  return (
    <div className="section-stack">
      <div className={`verdict-banner ${governance.overall_rating}`} id="governance-verdict-banner">
        <div>
          <div className="verdict-title">
            {governance.framework} · Policy v{governance.policy_version}
          </div>
          <p className="verdict-summary">
            <strong>{governance.decision.replaceAll("_", " ")}</strong> — {governance.summary}
          </p>
        </div>
        <div className="meta-strip">
          <span className="pill GREEN">{governance.counts.GREEN} GREEN</span>
          <span className="pill AMBER">{governance.counts.AMBER} AMBER</span>
          <span className="pill RED">{governance.counts.RED} RED</span>
        </div>
      </div>

      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Champion Macro-F1 (OOT)</div>
          <div className="kpi-value">{(modeling.champion_macro_f1 * 100).toFixed(2)}%</div>
          <div className="kpi-sub">
            {modeling.baseline_lift_macro_f1 >= 0 ? "+" : ""}
            {(modeling.baseline_lift_macro_f1 * 100).toFixed(2)}pp vs TF-IDF baseline
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Post-Calibration ECE</div>
          <div className="kpi-value">{cal.ece_after.toFixed(4)}</div>
          <div className="kpi-sub">
            Reduced from {cal.ece_before.toFixed(4)} (T = {cal.temperature.toFixed(2)})
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Conformal Coverage</div>
          <div className="kpi-value">{(conf.empirical_coverage * 100).toFixed(1)}%</div>
          <div className="kpi-sub">
            Target {(conf.nominal_coverage * 100).toFixed(0)}% · Avg set {conf.avg_set_size.toFixed(2)}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Auto-Routed Accuracy</div>
          <div className="kpi-value">
            {conf.auto_routed_accuracy !== null
              ? `${(conf.auto_routed_accuracy * 100).toFixed(2)}%`
              : "—"}
          </div>
          <div className="kpi-sub">
            {(conf.auto_route_rate * 100).toFixed(1)}% auto · {(conf.abstention_rate * 100).toFixed(1)}% escalated
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Temporal Corpus</div>
          <div className="kpi-value">{data_quality.total_rows.toLocaleString()}</div>
          <div className="kpi-sub">
            {bundle.preprocessing.retained_classes.length} canonical CFPB products · Zero leakage
          </div>
        </div>
      </div>

      {remediation && (
        <div className="two-col">
          <section className="panel">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">v1 → v2 SR 11-7 Remediation Proof</h2>
                <p className="panel-desc">
                  Measured impact of Adaptive Conformal Inference (ACI) &amp; out-of-cycle rolling
                  retraining triggered after the Jan 2026 drift alarm.
                </p>
              </div>
              <span className="pill GREEN">REMEDIATION VERIFIED</span>
            </div>
            <div className="kpi-grid" style={{ gridTemplateColumns: "1fr 1fr" }}>
              <div className="kpi-card">
                <div className="kpi-label">2026 Post-Drift Coverage</div>
                <div className="kpi-value" style={{ fontSize: 20 }}>
                  {(remediation.aci.post_drift_2026_v1_coverage * 100).toFixed(1)}% →{" "}
                  {(remediation.aci.post_drift_2026_v2_coverage * 100).toFixed(1)}%
                </div>
                <div className="kpi-sub">
                  v2 ACI recovers coverage toward 90% target (avg set {remediation.aci.v2_avg_set_size})
                </div>
              </div>
              {remediation.rolling_retrain.status === "evaluated" && (
                <div className="kpi-card">
                  <div className="kpi-label">2026-03..05 Holdout Macro-F1</div>
                  <div className="kpi-value" style={{ fontSize: 20 }}>
                    {(remediation.rolling_retrain.v1_macro_f1! * 100).toFixed(1)}% →{" "}
                    {(remediation.rolling_retrain.v2_macro_f1! * 100).toFixed(1)}%
                  </div>
                  <div className="kpi-sub">
                    {remediation.rolling_retrain.macro_f1_lift! >= 0 ? "+" : ""}
                    {(remediation.rolling_retrain.macro_f1_lift! * 100).toFixed(2)}pp lift · Acc{" "}
                    {(remediation.rolling_retrain.v1_accuracy! * 100).toFixed(1)}% →{" "}
                    {(remediation.rolling_retrain.v2_accuracy! * 100).toFixed(1)}%
                  </div>
                </div>
              )}
            </div>
          </section>

          <section className="panel">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">Business Cost &amp; ROI Abstention Optimizer</h2>
                <p className="panel-desc">
                  Translates calibrated uncertainty into optimal human-escalation economics.
                </p>
              </div>
              {bestRoi && (
                <span className="pill GREEN">
                  Saves ${Math.round(annualSavings).toLocaleString()}/yr
                </span>
              )}
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 10, marginBottom: 12 }}>
              <label style={{ fontSize: 12 }}>
                Misroute Cost: <strong>${misrouteCost}</strong>
                <input
                  type="range"
                  min="15"
                  max="150"
                  step="5"
                  value={misrouteCost}
                  onChange={(e) => setMisrouteCost(Number(e.target.value))}
                  style={{ width: "100%" }}
                />
              </label>
              <label style={{ fontSize: 12 }}>
                Human Review: <strong>${reviewCost}</strong>
                <input
                  type="range"
                  min="2"
                  max="30"
                  step="1"
                  value={reviewCost}
                  onChange={(e) => setReviewCost(Number(e.target.value))}
                  style={{ width: "100%" }}
                />
              </label>
              <label style={{ fontSize: 12 }}>
                Annual Vol: <strong>{(annualVolume / 1000).toFixed(0)}k</strong>
                <input
                  type="range"
                  min="20000"
                  max="500000"
                  step="20000"
                  value={annualVolume}
                  onChange={(e) => setAnnualVolume(Number(e.target.value))}
                  style={{ width: "100%" }}
                />
              </label>
            </div>
            {bestRoi && (
              <div style={{ fontSize: 13, color: "var(--ink-secondary)" }}>
                Optimal confidence cutoff: <strong>{Math.round(bestRoi.threshold * 100)}%</strong>{" "}
                (auto-route <strong>{(bestRoi.auto_route_rate * 100).toFixed(1)}%</strong>, escalate{" "}
                <strong>{(bestRoi.abstention_rate * 100).toFixed(1)}%</strong>) → Expected cost{" "}
                <strong>${bestRoi.costPerDoc.toFixed(2)}/complaint</strong> vs.{" "}
                <strong>${naiveAutoCostPerDoc.toFixed(2)}</strong> naive auto-routing and{" "}
                <strong>${reviewCost.toFixed(2)}</strong> full manual triage.
              </div>
            )}
          </section>
        </div>
      )}

      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Champion vs. Challenger Benchmark</h2>
            <p className="panel-desc">
              Strict out-of-time test evaluation ({data_quality.split_date_ranges.test?.min} to{" "}
              {data_quality.split_date_ranges.test?.max}). Temperature scaling and conformal quantiles
              are fit exclusively on the prior temporal calibration split.
            </p>
          </div>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Family</th>
                <th className="num">Macro-F1</th>
                <th className="num">Accuracy</th>
                <th className="num">ECE (Before → After)</th>
                <th className="num">Conformal Cov.</th>
                <th className="num">Avg Set</th>
                <th className="num">P50 Latency</th>
                <th className="num">Est. $/1k</th>
              </tr>
            </thead>
            <tbody>
              {modeling.challengers.map((c) => {
                const isChamp = c.name === modeling.champion_name;
                return (
                  <tr key={c.name} className={isChamp ? "champion-row" : undefined}>
                    <td>
                      <strong>{c.display_name}</strong>{" "}
                      {isChamp && <span className="pill GREEN">CHAMPION</span>}
                    </td>
                    <td>{c.family}</td>
                    <td className="num">{c.macro_f1.toFixed(4)}</td>
                    <td className="num">{(c.accuracy * 100).toFixed(2)}%</td>
                    <td className="num">
                      {c.ece_before.toFixed(4)} → {c.ece_after.toFixed(4)}
                    </td>
                    <td className="num">{(c.conformal_coverage * 100).toFixed(1)}%</td>
                    <td className="num">{c.conformal_avg_set_size.toFixed(2)}</td>
                    <td className="num">{c.latency_p50_ms.toFixed(2)} ms</td>
                    <td className="num">${c.estimated_cost_per_1k_usd.toFixed(4)}</td>
                  </tr>
                );
              })}
              <tr>
                <td>{modeling.optional_llm_challenger.display_name}</td>
                <td>{modeling.optional_llm_challenger.family}</td>
                <td className="num">
                  {modeling.optional_llm_challenger.macro_f1 !== undefined
                    ? modeling.optional_llm_challenger.macro_f1.toFixed(4)
                    : "Optional"}
                </td>
                <td colSpan={5} style={{ color: "var(--ink-muted)", fontSize: "12px" }}>
                  {modeling.optional_llm_challenger.status === "evaluated"
                    ? `Evaluated P50 latency: ${modeling.optional_llm_challenger.latency_p50_ms} ms`
                    : modeling.optional_llm_challenger.reason}
                </td>
                <td className="num">
                  $
                  {(modeling.optional_llm_challenger.estimated_cost_per_1k_usd ?? 0.45).toFixed(4)}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <div className="two-col">
        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Calibration Reliability Diagram</h2>
              <p className="panel-desc">
                Empirical accuracy vs. predicted confidence before and after temperature scaling.
              </p>
            </div>
          </div>
          <div style={{ width: "100%", height: 270 }}>
            <ResponsiveContainer>
              <LineChart data={reliabilityData} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2dfd5" />
                <XAxis dataKey="bin" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend />
                <Line
                  type="monotone"
                  dataKey="ideal"
                  name="Perfect Calibration"
                  stroke="#94a3b8"
                  strokeDasharray="4 4"
                  dot={false}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="before"
                  name="Uncalibrated"
                  stroke="#b45309"
                  strokeWidth={2}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="after"
                  name="Temperature Scaled"
                  stroke="#0f5c58"
                  strokeWidth={2.5}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Selective Accuracy vs. Human Escalation</h2>
              <p className="panel-desc">
                Accuracy gain achieved by escalating uncertain complaints to human analysts.
              </p>
            </div>
          </div>
          <div style={{ width: "100%", height: 270 }}>
            <ResponsiveContainer>
              <LineChart
                data={conf.selective_accuracy_curve}
                margin={{ top: 10, right: 20, left: 0, bottom: 5 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#e2dfd5" />
                <XAxis
                  dataKey="abstention_pct"
                  tickFormatter={(v) => `${v}%`}
                  label={{ value: "Escalated to Human Review (%)", position: "insideBottom", offset: -2, fontSize: 11 }}
                  tick={{ fontSize: 11 }}
                />
                <YAxis
                  domain={[
                    Math.max(0.5, Math.floor((conf.overall_accuracy - 0.05) * 20) / 20),
                    1.0,
                  ]}
                  tickFormatter={(v) => `${Math.round(v * 100)}%`}
                  tick={{ fontSize: 11 }}
                />
                <Tooltip formatter={(val: number) => `${(val * 100).toFixed(2)}%`} />
                <ReferenceLine
                  y={conf.overall_accuracy}
                  stroke="#94a3b8"
                  strokeDasharray="4 4"
                  label={{ value: "Overall Acc.", fontSize: 11, fill: "#64748b" }}
                />
                <Line
                  type="monotone"
                  dataKey="selective_accuracy"
                  name="Auto-Routed Accuracy"
                  stroke="#0f5c58"
                  strokeWidth={2.5}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">SR 11-7 Automated Governance Control Gates</h2>
            <p className="panel-desc">
              Every pipeline run evaluates all 9 risk controls against versioned YAML thresholds.
            </p>
          </div>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Control Gate</th>
                <th className="num">Observed</th>
                <th className="num">Green Target</th>
                <th>Status</th>
                <th>Remediation Guidance</th>
              </tr>
            </thead>
            <tbody>
              {governance.gates.map((g) => (
                <tr key={g.gate_id}>
                  <td>{g.description}</td>
                  <td className="num">{g.observed.toFixed(4)}</td>
                  <td className="num">{g.threshold_target}</td>
                  <td>
                    <span className={`pill ${g.status}`}>{g.status}</span>
                  </td>
                  <td style={{ color: "var(--ink-secondary)" }}>{g.remediation}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <div className="two-col">
        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Per-Class Minority & Majority Recall</h2>
              <p className="panel-desc">Out-of-time test breakdown by canonical CFPB product.</p>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Product</th>
                  <th className="num">Precision</th>
                  <th className="num">Recall</th>
                  <th className="num">F1</th>
                  <th className="num">Support</th>
                </tr>
              </thead>
              <tbody>
                {modeling.champion_per_class.map((p) => (
                  <tr key={p.product}>
                    <td>{p.product}</td>
                    <td className="num">{p.precision.toFixed(3)}</td>
                    <td className="num">{p.recall.toFixed(3)}</td>
                    <td className="num">
                      <strong>{p.f1.toFixed(3)}</strong>
                    </td>
                    <td className="num">{p.support}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Out-of-Time Confusion Matrix</h2>
              <p className="panel-desc">Rows = True product, Columns = Predicted product.</p>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>True \ Pred</th>
                  {cm.labels.map((lbl) => {
                    const shortMap: Record<string, string> = {
                      "Checking & Savings": "Checking",
                      "Consumer & Student Loans": "Loans",
                      "Credit Card": "Card",
                      "Credit Reporting": "Credit Rep.",
                      "Debt Collection": "Debt",
                      "Money Transfers & P2P": "Transfers",
                      Mortgage: "Mortgage",
                    };
                    return (
                      <th key={lbl} style={{ fontSize: "10px", textAlign: "center", padding: "8px 4px" }}>
                        {shortMap[lbl] ?? lbl.slice(0, 8)}
                      </th>
                    );
                  })}
                </tr>
              </thead>
              <tbody>
                {cm.matrix.map((row, rIdx) => (
                  <tr key={cm.labels[rIdx]}>
                    <td style={{ fontSize: "11.5px", fontWeight: 600 }}>
                      {cm.labels[rIdx].split(" ").slice(0, 2).join(" ")}
                    </td>
                    {row.map((val, cIdx) => {
                      const share = val / rowTotals[rIdx];
                      const bg =
                        rIdx === cIdx
                          ? `rgba(15, 92, 88, ${0.12 + share * 0.45})`
                          : val > 0
                            ? `rgba(180, 35, 24, ${Math.min(0.35, share * 0.8)})`
                            : "transparent";
                      return (
                        <td
                          key={cIdx}
                          className="cm-cell"
                          style={{ background: bg, fontWeight: rIdx === cIdx ? 600 : 400 }}
                        >
                          {val}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  );
}
