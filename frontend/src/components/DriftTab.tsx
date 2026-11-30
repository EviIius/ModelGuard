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

export function DriftTab({ bundle }: Props) {
  const { drift, topics, modeling, remediation } = bundle;

  const aciMap = new Map(
    (remediation?.aci.monthly_series ?? []).map((m) => [m.year_month, m.v2_aci_coverage])
  );
  const mergedSeries = drift.monthly_series.map((m) => ({
    ...m,
    v2_aci_coverage: aciMap.get(m.year_month) ?? null,
  }));

  return (
    <div className="section-stack">
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Months Monitored</div>
          <div className="kpi-value">{drift.months_monitored}</div>
          <div className="kpi-sub">Post-cutoff chronological production replay</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Peak Feature PSI</div>
          <div className="kpi-value">{drift.max_feature_psi.toFixed(4)}</div>
          <div className="kpi-sub">AMBER &gt; 0.10 · RED &gt; 0.25</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Peak Embedding Shift</div>
          <div className="kpi-value">{drift.max_embedding_drift.toFixed(4)}</div>
          <div className="kpi-sub">MiniLM-L6-v2 centroid cosine shift</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Peak F1 Degradation</div>
          <div className="kpi-value">-{(drift.max_f1_degradation * 100).toFixed(2)}pp</div>
          <div className="kpi-sub">
            Reference OOT Macro-F1: {(drift.reference_macro_f1 * 100).toFixed(2)}%
          </div>
        </div>
      </div>

      <div className="two-col">
        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Rolling Macro-F1 &amp; Conformal Recovery (v1 vs v2 ACI)</h2>
              <p className="panel-desc">
                Shows v1 static coverage breaking under Jan 2026 drift while v2 Adaptive Conformal
                Inference (ACI) dynamically restores coverage toward 90%.
              </p>
            </div>
          </div>
          <div style={{ width: "100%", height: 280 }}>
            <ResponsiveContainer>
              <LineChart data={mergedSeries} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2dfd5" />
                <XAxis dataKey="year_month" tick={{ fontSize: 11 }} />
                <YAxis domain={[0.35, 1.0]} tickFormatter={(v) => `${Math.round(v * 100)}%`} tick={{ fontSize: 11 }} />
                <Tooltip formatter={(val: number) => `${(val * 100).toFixed(2)}%`} />
                <Legend />
                <ReferenceLine
                  y={modeling.champion_conformal.nominal_coverage}
                  stroke="#94a3b8"
                  strokeDasharray="4 4"
                  label={{ value: "Nominal 90%", fontSize: 11, fill: "#64748b" }}
                />
                <Line
                  type="monotone"
                  dataKey="macro_f1"
                  name="Monthly Macro-F1"
                  stroke="#64748b"
                  strokeWidth={1.8}
                  strokeDasharray="3 3"
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="conformal_coverage"
                  name="v1 Static Coverage"
                  stroke="#b42318"
                  strokeWidth={2}
                  isAnimationActive={false}
                />
                {remediation && (
                  <Line
                    type="monotone"
                    dataKey="v2_aci_coverage"
                    name="v2 Adaptive Conformal (ACI)"
                    stroke="#0f5c58"
                    strokeWidth={2.6}
                    isAnimationActive={false}
                  />
                )}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Input PSI & Semantic Embedding Drift</h2>
              <p className="panel-desc">
                Structural narrative drift (PSI) alongside MiniLM-L6-v2 semantic centroid shift.
              </p>
            </div>
          </div>
          <div style={{ width: "100%", height: 280 }}>
            <ResponsiveContainer>
              <LineChart data={drift.monthly_series} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2dfd5" />
                <XAxis dataKey="year_month" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend />
                <ReferenceLine y={0.1} stroke="#b45309" strokeDasharray="3 3" />
                <Line
                  type="monotone"
                  dataKey="max_feature_psi"
                  name="Max Feature PSI"
                  stroke="#b45309"
                  strokeWidth={2.2}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="embedding_centroid_shift"
                  name="Embedding Cosine Shift"
                  stroke="#0f5c58"
                  strokeWidth={2.2}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="abstention_rate"
                  name="Abstention Rate"
                  stroke="#64748b"
                  strokeDasharray="3 3"
                  strokeWidth={1.8}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {drift.alerts.length > 0 && (
        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Monitoring Alert Log ({drift.alerts.length})</h2>
              <p className="panel-desc">
                Cohorts breaching AMBER or RED feature PSI, semantic shift, or F1 degradation gates.
              </p>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Cohort</th>
                  <th>Severity</th>
                  <th>Triggered Signals</th>
                </tr>
              </thead>
              <tbody>
                {drift.alerts.map((a) => (
                  <tr key={`${a.year_month}-${a.summary}`}>
                    <td style={{ fontFamily: "var(--font-mono)" }}>{a.year_month}</td>
                    <td>
                      <span className={`pill ${a.severity}`}>{a.severity}</span>
                    </td>
                    <td>{a.summary}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Emerging Complaint Themes (c-TF-IDF Embedding Clusters)</h2>
            <p className="panel-desc">
              Ranked by share growth from the historical reference period to the monitoring horizon.
            </p>
          </div>
        </div>
        <div className="topic-grid">
          {topics.map((t) => (
            <article key={t.topic_id} className="topic-card">
              <div style={{ display: "flex", justifyContent: "space-between", gap: 8, alignItems: "flex-start" }}>
                <div>
                  <strong>{t.label}</strong>
                  <div style={{ fontSize: "12px", color: "var(--ink-muted)" }}>
                    Dominant: {t.dominant_product} · {t.total_docs.toLocaleString()} docs
                  </div>
                </div>
                <span className={`pill ${t.status}`}>
                  {t.growth_pp >= 0 ? "+" : ""}
                  {t.growth_pp.toFixed(2)}pp
                </span>
              </div>
              <div className="keyword-row">
                {t.keywords.map((kw) => (
                  <span key={kw} className="keyword-chip">
                    {kw}
                  </span>
                ))}
              </div>
              <p className="topic-snippet">{t.representative_snippet}</p>
            </article>
          ))}
        </div>
      </section>
    </div>
  );
}
