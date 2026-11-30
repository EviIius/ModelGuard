import { useMemo, useState, type ChangeEvent, type DragEvent } from "react";
import { Download, FileSpreadsheet, SlidersHorizontal, Upload } from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  DEFAULT_BYO_THRESHOLDS,
  generateSampleCreditFraudCsv,
  generateSampleSupportRouterCsv,
  runClientCsvAudit,
  type ByoAuditResult,
  type ByoThresholds,
} from "../utils/clientAudit";

function downloadTextFile(filename: string, content: string, mime = "text/markdown;charset=utf-8") {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export function ByoAuditTab() {
  const [csvText, setCsvText] = useState<string>(() => generateSampleCreditFraudCsv());
  const [datasetName, setDatasetName] = useState<string>("sample_credit_fraud_binary.csv");
  const [alpha, setAlpha] = useState<number>(0.1);
  const [confidenceFloor, setConfidenceFloor] = useState<number>(0.6);
  const [thresholds, setThresholds] = useState<ByoThresholds>(DEFAULT_BYO_THRESHOLDS);
  const [dragActive, setDragActive] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const auditResult: ByoAuditResult | null = useMemo(() => {
    try {
      setError(null);
      return runClientCsvAudit(csvText, datasetName, alpha, confidenceFloor, thresholds);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not audit CSV");
      return null;
    }
  }, [csvText, datasetName, alpha, confidenceFloor, thresholds]);

  function handleFile(file: File) {
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        setDatasetName(file.name);
        setCsvText(reader.result);
      }
    };
    reader.readAsText(file);
  }

  function onFileInput(e: ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0];
    if (f) handleFile(f);
  }

  function onDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setDragActive(false);
    const f = e.dataTransfer.files?.[0];
    if (f) handleFile(f);
  }

  const reliabilityData = useMemo(() => {
    if (!auditResult) return [];
    return auditResult.reliabilityAfter
      .map((a, i) => {
        const b = auditResult.reliabilityBefore[i];
        if (a.acc === null && b?.acc === null) return null;
        return { bin: a.bin, ideal: a.ideal, before: b?.acc ?? null, after: a.acc };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);
  }, [auditResult]);

  return (
    <div className="section-stack">
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Bring-Your-Own-Data SR 11-7 Validation Workbench</h2>
            <p className="panel-desc">
              Runs <strong>100% locally in your browser</strong> (no data leaves your machine). Drop
              any binary or multi-class classifier predictions CSV (<code>y_true</code> +{" "}
              <code>prob</code> or <code>prob_*</code> + optional <code>date</code> &amp; slice
              columns) to generate an instant calibration, conformal abstention, drift, and slice
              disparity audit.
            </p>
          </div>
          <div className="preset-row" style={{ marginBottom: 0 }}>
            <button
              type="button"
              className="btn-secondary"
              onClick={() => {
                setDatasetName("sample_credit_fraud_binary.csv");
                setCsvText(generateSampleCreditFraudCsv());
              }}
            >
              <FileSpreadsheet size={14} style={{ verticalAlign: "middle", marginRight: 5 }} />
              Sample: Credit Fraud (Binary)
            </button>
            <button
              type="button"
              className="btn-secondary"
              onClick={() => {
                setDatasetName("sample_support_nlp_4class.csv");
                setCsvText(generateSampleSupportRouterCsv());
              }}
            >
              <FileSpreadsheet size={14} style={{ verticalAlign: "middle", marginRight: 5 }} />
              Sample: Support Router (4-Class)
            </button>
            <button
              type="button"
              className="btn-secondary"
              onClick={() =>
                downloadTextFile(
                  "modelguard_template_predictions.csv",
                  generateSampleSupportRouterCsv(),
                  "text/csv;charset=utf-8"
                )
              }
            >
              <Download size={14} style={{ verticalAlign: "middle", marginRight: 5 }} />
              Download CSV Template
            </button>
          </div>
        </div>

        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={onDrop}
          style={{
            border: `2px dashed ${dragActive ? "var(--accent-primary)" : "var(--border-strong)"}`,
            borderRadius: "var(--radius-md)",
            padding: "20px",
            background: dragActive ? "var(--accent-primary-soft)" : "var(--bg-canvas)",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            flexWrap: "wrap",
            gap: 12,
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <Upload size={22} color="var(--accent-primary)" />
            <div>
              <strong>Drop your predictions CSV here</strong> or choose a file from disk.
              <div style={{ fontSize: 12, color: "var(--ink-muted)" }}>
                Active dataset: <code>{datasetName}</code>{" "}
                {auditResult && (
                  <>
                    · Detected target <code>{auditResult.detectedSchema.targetCol}</code>,{" "}
                    {auditResult.detectedSchema.probCols.length} prob col(s), slices:{" "}
                    <code>{auditResult.detectedSchema.sliceCols.join(", ") || "none"}</code>
                  </>
                )}
              </div>
            </div>
          </div>
          <label className="btn-primary" style={{ cursor: "pointer" }}>
            Choose CSV File
            <input
              type="file"
              accept=".csv,text/csv"
              onChange={onFileInput}
              style={{ display: "none" }}
            />
          </label>
        </div>

        {error && (
          <div className="verdict-banner RED" style={{ marginTop: 14 }}>
            <span>{error}</span>
          </div>
        )}
      </section>

      <section className="panel">
        <div className="panel-header">
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <SlidersHorizontal size={17} color="var(--accent-primary)" />
            <h2 className="panel-title">Live SR 11-7 Policy Controls &amp; Calibration Settings</h2>
          </div>
          {auditResult && (
            <button
              type="button"
              className="btn-primary"
              onClick={() =>
                downloadTextFile(
                  `${datasetName.replace(/\.csv$/i, "")}_sr11_7_report.md`,
                  auditResult.markdownReport
                )
              }
            >
              <Download size={15} />
              Export SR 11-7 Report (.md)
            </button>
          )}
        </div>
        <div className="kpi-grid">
          <label className="kpi-card" style={{ display: "block" }}>
            <div className="kpi-label">Conformal Target Coverage</div>
            <div className="kpi-value" style={{ fontSize: 18 }}>
              {Math.round((1 - alpha) * 100)}%
            </div>
            <input
              type="range"
              min="0.02"
              max="0.25"
              step="0.01"
              value={alpha}
              onChange={(e) => setAlpha(Number(e.target.value))}
              style={{ width: "100%", marginTop: 6 }}
            />
          </label>
          <label className="kpi-card" style={{ display: "block" }}>
            <div className="kpi-label">Abstention Floor</div>
            <div className="kpi-value" style={{ fontSize: 18 }}>
              {Math.round(confidenceFloor * 100)}%
            </div>
            <input
              type="range"
              min="0.40"
              max="0.90"
              step="0.05"
              value={confidenceFloor}
              onChange={(e) => setConfidenceFloor(Number(e.target.value))}
              style={{ width: "100%", marginTop: 6 }}
            />
          </label>
          <label className="kpi-card" style={{ display: "block" }}>
            <div className="kpi-label">Gate: Min Macro-F1</div>
            <div className="kpi-value" style={{ fontSize: 18 }}>
              {thresholds.minMacroF1.toFixed(2)}
            </div>
            <input
              type="range"
              min="0.50"
              max="0.95"
              step="0.02"
              value={thresholds.minMacroF1}
              onChange={(e) =>
                setThresholds((t) => ({ ...t, minMacroF1: Number(e.target.value) }))
              }
              style={{ width: "100%", marginTop: 6 }}
            />
          </label>
          <label className="kpi-card" style={{ display: "block" }}>
            <div className="kpi-label">Gate: Max ECE</div>
            <div className="kpi-value" style={{ fontSize: 18 }}>
              {thresholds.maxEce.toFixed(3)}
            </div>
            <input
              type="range"
              min="0.015"
              max="0.12"
              step="0.005"
              value={thresholds.maxEce}
              onChange={(e) => setThresholds((t) => ({ ...t, maxEce: Number(e.target.value) }))}
              style={{ width: "100%", marginTop: 6 }}
            />
          </label>
          <label className="kpi-card" style={{ display: "block" }}>
            <div className="kpi-label">Gate: Max Slice Gap</div>
            <div className="kpi-value" style={{ fontSize: 18 }}>
              {thresholds.maxSliceGap.toFixed(2)}
            </div>
            <input
              type="range"
              min="0.02"
              max="0.20"
              step="0.01"
              value={thresholds.maxSliceGap}
              onChange={(e) =>
                setThresholds((t) => ({ ...t, maxSliceGap: Number(e.target.value) }))
              }
              style={{ width: "100%", marginTop: 6 }}
            />
          </label>
        </div>
      </section>

      {auditResult && (
        <>
          <div className={`verdict-banner ${auditResult.overallRating}`}>
            <div>
              <div className="verdict-title">
                BYO Audit Verdict · {auditResult.datasetName} ({auditResult.totalRows.toLocaleString()}{" "}
                rows · {auditResult.classNames.length} classes)
              </div>
              <p className="verdict-summary">
                <strong>{auditResult.decision.replaceAll("_", " ")}</strong> — Calibrated on{" "}
                {auditResult.calRows} rows, evaluated out-of-sample on {auditResult.evalRows} rows.
              </p>
            </div>
            <span className={`pill ${auditResult.overallRating}`}>{auditResult.overallRating}</span>
          </div>

          <div className="kpi-grid">
            <div className="kpi-card">
              <div className="kpi-label">Macro-F1</div>
              <div className="kpi-value">{(auditResult.metrics.macroF1 * 100).toFixed(2)}%</div>
              <div className="kpi-sub">Accuracy: {(auditResult.metrics.accuracy * 100).toFixed(2)}%</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Temperature-Scaled ECE</div>
              <div className="kpi-value">{auditResult.metrics.eceAfter.toFixed(4)}</div>
              <div className="kpi-sub">
                Before: {auditResult.metrics.eceBefore.toFixed(4)} (T ={" "}
                {auditResult.metrics.temperature.toFixed(2)})
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Conformal Coverage</div>
              <div className="kpi-value">
                {(auditResult.metrics.conformalCoverage * 100).toFixed(1)}%
              </div>
              <div className="kpi-sub">
                Target {Math.round((1 - alpha) * 100)}% · Avg set{" "}
                {auditResult.metrics.avgSetSize.toFixed(2)}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Auto-Routed Accuracy</div>
              <div className="kpi-value">
                {auditResult.metrics.autoRoutedAccuracy !== null
                  ? `${(auditResult.metrics.autoRoutedAccuracy * 100).toFixed(2)}%`
                  : "—"}
              </div>
              <div className="kpi-sub">
                {(auditResult.metrics.autoRouteRate * 100).toFixed(1)}% auto ·{" "}
                {(auditResult.metrics.abstentionRate * 100).toFixed(1)}% escalated
              </div>
            </div>
          </div>

          <div className="two-col">
            <section className="panel">
              <h2 className="panel-title">Reliability Diagram (Before vs. After Calibration)</h2>
              <div style={{ width: "100%", height: 250, marginTop: 12 }}>
                <ResponsiveContainer>
                  <LineChart data={reliabilityData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2dfd5" />
                    <XAxis dataKey="bin" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend />
                    <Line
                      type="monotone"
                      dataKey="ideal"
                      name="Ideal"
                      stroke="#94a3b8"
                      strokeDasharray="4 4"
                      dot={false}
                      isAnimationActive={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="before"
                      name="Raw Probabilities"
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
              <h2 className="panel-title">Selective Accuracy vs. Human Escalation</h2>
              <div style={{ width: "100%", height: 250, marginTop: 12 }}>
                <ResponsiveContainer>
                  <LineChart data={auditResult.selectiveCurve}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2dfd5" />
                    <XAxis dataKey="abstention_pct" tickFormatter={(v) => `${v}%`} tick={{ fontSize: 11 }} />
                    <YAxis
                      domain={["auto", 1]}
                      tickFormatter={(v) => `${Math.round(v * 100)}%`}
                      tick={{ fontSize: 11 }}
                    />
                    <Tooltip formatter={(val: number) => `${(val * 100).toFixed(2)}%`} />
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
            <h2 className="panel-title">Live SR 11-7 Control Gate Evaluation</h2>
            <div className="table-wrap" style={{ marginTop: 10 }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Control Gate</th>
                    <th className="num">Observed</th>
                    <th className="num">Target</th>
                    <th>Status</th>
                    <th>Guidance</th>
                  </tr>
                </thead>
                <tbody>
                  {auditResult.gates.map((g) => (
                    <tr key={g.gate_id}>
                      <td>{g.description}</td>
                      <td className="num">{g.observed.toFixed(4)}</td>
                      <td className="num">{g.target}</td>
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

          {auditResult.slices.length > 0 && (
            <section className="panel">
              <h2 className="panel-title">
                Detected Sub-Population Slices (Worst: {auditResult.worstSlice})
              </h2>
              <div className="table-wrap" style={{ marginTop: 10 }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Dimension</th>
                      <th>Slice</th>
                      <th className="num">Support</th>
                      <th className="num">Macro-F1</th>
                      <th className="num">Gap</th>
                      <th className="num">Coverage</th>
                      <th className="num">Abstain</th>
                    </tr>
                  </thead>
                  <tbody>
                    {auditResult.slices.map((s) => (
                      <tr key={`${s.dimension}-${s.slice_value}`}>
                        <td>{s.dimension}</td>
                        <td>{s.slice_value}</td>
                        <td className="num">{s.support}</td>
                        <td className="num">{s.macro_f1.toFixed(4)}</td>
                        <td className="num">
                          <span
                            className={`pill ${
                              s.f1_gap_vs_overall > thresholds.maxSliceGap * 1.75
                                ? "RED"
                                : s.f1_gap_vs_overall > thresholds.maxSliceGap
                                  ? "AMBER"
                                  : "GREEN"
                            }`}
                          >
                            {s.f1_gap_vs_overall > 0
                              ? `-${s.f1_gap_vs_overall.toFixed(3)}`
                              : `+${Math.abs(s.f1_gap_vs_overall).toFixed(3)}`}
                          </span>
                        </td>
                        <td className="num">{(s.conformal_coverage * 100).toFixed(1)}%</td>
                        <td className="num">{(s.abstention_rate * 100).toFixed(1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </>
      )}
    </div>
  );
}
