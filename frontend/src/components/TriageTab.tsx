import { useState, type ReactNode } from "react";
import { AlertTriangle, CheckCircle2, Play, ShieldAlert } from "lucide-react";
import { scoreComplaintNarrative } from "../api";
import type { PredictResponse } from "../types";

interface Props {
  sourceMode: "live_api" | "static_snapshot";
}

const PRESETS = [
  {
    id: "credit-dispute",
    label: "Credit Report Identity Theft (Auto-Route)",
    text: "I discovered two unauthorized hard inquiries and an inaccurate 60-day late payment from XXXX on my Experian and Equifax credit reports. I submitted an identity theft dispute letter with supporting police documentation, but the credit reporting agency verified the fraudulent tradelines without investigation.",
  },
  {
    id: "mortgage-escrow",
    label: "Mortgage Escrow Misapplication (Auto-Route)",
    text: "My residential mortgage servicer failed to disburse my annual county property taxes from our escrow account on time, resulting in a delinquent tax penalty. They then recalculated our monthly escrow shortage incorrectly and increased our home loan payment by $340 per month without providing an itemized escrow analysis.",
  },
  {
    id: "ambiguous-multi",
    label: "Ambiguous Multi-Product Dispute (Abstention Test)",
    text: "After I disputed a $620 unauthorized transfer from my online checking account linked to my credit card rewards profile, the bank closed my account and forwarded the disputed balance to an outside collection agency who began reporting the unresolved dispute on my personal file.",
  },
  {
    id: "ood-offtopic",
    label: "Out-of-Distribution Non-Financial Text (OOD Gate)",
    text: "The espresso grinder arrived with a bent stainless steel burr assembly and the ceramic dripper chipped during transit. I tried brewing a single-origin Ethiopian pour-over roast at 93 degrees Celsius, but the grind distribution was uneven and bitter.",
  },
];

function renderHighlightedNarrative(
  text: string,
  spans: PredictResponse["highlight_spans"]
): ReactNode[] {
  if (!spans.length) {
    return [text];
  }
  const nodes: ReactNode[] = [];
  let cursor = 0;
  spans.forEach((sp, idx) => {
    if (sp.start > cursor) {
      nodes.push(text.slice(cursor, sp.start));
    }
    nodes.push(
      <mark
        key={`${sp.start}-${idx}`}
        className={sp.direction === "supporting" ? "tok-supporting" : "tok-opposing"}
        title={`Term: "${sp.term}" | Log-odds weight: ${sp.weight > 0 ? "+" : ""}${sp.weight}`}
      >
        {text.slice(sp.start, sp.end)}
      </mark>
    );
    cursor = sp.end;
  });
  if (cursor < text.length) {
    nodes.push(text.slice(cursor));
  }
  return nodes;
}

export function TriageTab({ sourceMode }: Props) {
  const [narrative, setNarrative] = useState<string>(PRESETS[0].text);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleAnalyze() {
    setLoading(true);
    setError(null);
    try {
      const resp = await scoreComplaintNarrative(narrative);
      setResult(resp);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to score narrative");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="section-stack">
      {sourceMode === "static_snapshot" && (
        <div className="callout-ethics">
          <strong>Static Snapshot Mode:</strong> Live scoring requires the FastAPI inference service
          running at <code>/api/predict</code> (<code>make serve</code> or{" "}
          <code>docker compose up</code>). All historical scorecard, drift, and audit tabs remain
          fully interactive offline.
        </div>
      )}

      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Live Complaint Triage & Conformal Abstention Sandbox</h2>
            <p className="panel-desc">
              Paste a synthetic consumer complaint narrative (never enter real PII) to inspect
              calibrated probabilities, conformal prediction sets, token attributions, and semantic
              OOD gating.
            </p>
          </div>
        </div>

        <div className="preset-row">
          {PRESETS.map((p) => (
            <button
              key={p.id}
              type="button"
              className="btn-secondary"
              id={`preset-${p.id}`}
              onClick={() => {
                setNarrative(p.text);
                setError(null);
              }}
            >
              {p.label}
            </button>
          ))}
        </div>

        <textarea
          id="triage-narrative-input"
          className="narrative-input"
          value={narrative}
          onChange={(e) => setNarrative(e.target.value)}
          placeholder="Enter a synthetic consumer financial complaint narrative (minimum 15 characters)..."
        />

        <div style={{ marginTop: 12, display: "flex", alignItems: "center", gap: 12 }}>
          <button
            type="button"
            id="triage-submit-btn"
            className="btn-primary"
            disabled={loading || narrative.trim().length < 15}
            onClick={handleAnalyze}
          >
            <Play size={15} />
            {loading ? "Scoring & Auditing..." : "Run Triage & MRM Controls"}
          </button>
          {result && (
            <span className="meta-tag">
              Model: {result.champion_model} · {result.latency_ms.toFixed(1)} ms
            </span>
          )}
        </div>

        {error && (
          <div className="verdict-banner RED" style={{ marginTop: 14 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <AlertTriangle size={16} />
              <span>{error}</span>
            </div>
          </div>
        )}
      </section>

      {result && (
        <>
          <div
            className={`verdict-banner ${result.routing_decision === "AUTO_ROUTE" ? "GREEN" : "AMBER"}`}
            id="triage-routing-result"
          >
            <div>
              <div className="verdict-title" style={{ display: "flex", alignItems: "center", gap: 6 }}>
                {result.routing_decision === "AUTO_ROUTE" ? (
                  <CheckCircle2 size={16} />
                ) : (
                  <ShieldAlert size={16} />
                )}
                Routing Control Decision: {result.routing_decision.replaceAll("_", " ")}
              </div>
              <p className="verdict-summary">
                Top Prediction: <strong>{result.predicted_product}</strong> (
                {(result.confidence * 100).toFixed(1)}% calibrated confidence) —{" "}
                {result.routing_reasons.join(" · ")}
              </p>
            </div>
            <div className="meta-strip">
              <span className="meta-tag">
                Conformal Set ({Math.round((1 - result.conformal_alpha) * 100)}% cov):{" "}
                <strong>{result.conformal_prediction_set.join(", ")}</strong>
              </span>
            </div>
          </div>

          <div className="two-col">
            <section className="panel">
              <div className="panel-header">
                <div>
                  <h2 className="panel-title">Calibrated Product Probabilities</h2>
                  <p className="panel-desc">
                    Teal bars are inside the Split Conformal prediction set (
                    {Math.round((1 - result.conformal_alpha) * 100)}% marginal coverage guarantee).
                  </p>
                </div>
              </div>
              <div className="prob-list">
                {result.probabilities.map((row) => (
                  <div key={row.product} className="prob-item">
                    <div className="prob-header">
                      <span>
                        {row.product}{" "}
                        {row.in_conformal_set && <span className="pill GREEN">IN SET</span>}
                      </span>
                      <span className="num">{(row.probability * 100).toFixed(1)}%</span>
                    </div>
                    <div className="prob-track">
                      <div
                        className={`prob-fill ${row.in_conformal_set ? "" : "outside"}`}
                        style={{ width: `${Math.max(1.5, row.probability * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </section>

            <section className="panel">
              <div className="panel-header">
                <div>
                  <h2 className="panel-title">Semantic OOD & Emerging Theme Match</h2>
                  <p className="panel-desc">
                    Cosine distance to nearest MiniLM-L6-v2 training class centroid vs.
                    99th-percentile calibration gate.
                  </p>
                </div>
              </div>
              <div className="kpi-grid" style={{ gridTemplateColumns: "1fr 1fr" }}>
                <div className="kpi-card">
                  <div className="kpi-label">OOD Cosine Distance</div>
                  <div className="kpi-value">{result.ood_assessment.cosine_distance.toFixed(4)}</div>
                  <div className="kpi-sub">
                    Threshold: {result.ood_assessment.threshold.toFixed(4)} ·{" "}
                    <span className={`pill ${result.ood_assessment.is_ood ? "RED" : "GREEN"}`}>
                      {result.ood_assessment.is_ood ? "OOD FLAGGED" : "IN-DISTRIBUTION"}
                    </span>
                  </div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Calibration Percentile</div>
                  <div className="kpi-value">
                    {result.ood_assessment.calibration_percentile.toFixed(1)}%
                  </div>
                  <div className="kpi-sub">Higher means further from historical complaints</div>
                </div>
              </div>
              {result.nearest_theme && (
                <div style={{ marginTop: 14 }} className="topic-card">
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <strong>Nearest Theme: {result.nearest_theme.label}</strong>
                    <span className="meta-tag">
                      sim {result.nearest_theme.similarity.toFixed(3)}
                    </span>
                  </div>
                  <div className="keyword-row">
                    {result.nearest_theme.keywords.map((kw) => (
                      <span key={kw} className="keyword-chip">
                        {kw}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </section>
          </div>

          <section className="panel">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">Token-Level Explainability</h2>
                <p className="panel-desc">
                  Method: <code>{result.explanation_method}</code>. Green tokens push toward{" "}
                  <strong>{result.predicted_product}</strong>; red tokens pull toward competing
                  products.
                </p>
              </div>
            </div>
            <div className="highlight-box">
              {renderHighlightedNarrative(
                narrative.trim().replace(/\s+/g, " "),
                result.highlight_spans
              )}
            </div>
            <div className="keyword-row" style={{ marginTop: 12 }}>
              {result.top_terms.map((t) => (
                <span
                  key={t.term}
                  className={`pill ${t.direction === "supporting" ? "GREEN" : "RED"}`}
                >
                  {t.term} ({t.weight > 0 ? "+" : ""}
                  {t.weight.toFixed(3)})
                </span>
              ))}
            </div>
          </section>
        </>
      )}
    </div>
  );
}
