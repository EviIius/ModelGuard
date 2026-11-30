import { useEffect, useState } from "react";
import { Activity, FileCheck2, Scale, ShieldCheck, Upload } from "lucide-react";
import { fetchValidationBundle, type LoadedBundle } from "./api";
import { AuditTab } from "./components/AuditTab";
import { ByoAuditTab } from "./components/ByoAuditTab";
import { DriftTab } from "./components/DriftTab";
import { ScorecardTab } from "./components/ScorecardTab";
import { TriageTab } from "./components/TriageTab";

type TabId = "scorecard" | "byo" | "triage" | "drift" | "audit";

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>("scorecard");
  const [loaded, setLoaded] = useState<LoadedBundle | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let mounted = true;
    fetchValidationBundle()
      .then((res) => {
        if (mounted) setLoaded(res);
      })
      .catch((err) => {
        if (mounted) setError(err instanceof Error ? err.message : "Failed to load validation data");
      });
    return () => {
      mounted = false;
    };
  }, []);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand-row">
            <div>
              <h1 className="brand-title">ModelGuard</h1>
              <p className="brand-subtitle">
                Universal SR 11-7 ML Validation Workbench · Conformal Abstention, Drift &amp; CFPB
                NLP Flagship
              </p>
            </div>
            {loaded && (
              <div className="meta-strip">
                <span className={`pill ${loaded.bundle.governance.overall_rating}`}>
                  CFPB v1: {loaded.bundle.governance.overall_rating}
                </span>
                <span className="meta-tag">
                  {loaded.source === "live_api" ? "Live FastAPI" : "Static / Browser Mode"} ·{" "}
                  {loaded.bundle.generated_at}
                </span>
              </div>
            )}
          </div>

          <nav className="tabs-nav" aria-label="Governance Console Views">
            <button
              type="button"
              id="tab-scorecard"
              className={`tab-btn ${activeTab === "scorecard" ? "active" : ""}`}
              onClick={() => setActiveTab("scorecard")}
            >
              <ShieldCheck size={16} />
              Scorecard &amp; v2 ROI
            </button>
            <button
              type="button"
              id="tab-byo"
              className={`tab-btn ${activeTab === "byo" ? "active" : ""}`}
              onClick={() => setActiveTab("byo")}
            >
              <Upload size={16} />
              Audit Your Own Data (CSV)
            </button>
            <button
              type="button"
              id="tab-triage"
              className={`tab-btn ${activeTab === "triage" ? "active" : ""}`}
              onClick={() => setActiveTab("triage")}
            >
              <Scale size={16} />
              Live Triage Sandbox
            </button>
            <button
              type="button"
              id="tab-drift"
              className={`tab-btn ${activeTab === "drift" ? "active" : ""}`}
              onClick={() => setActiveTab("drift")}
            >
              <Activity size={16} />
              Drift &amp; ACI Recovery
            </button>
            <button
              type="button"
              id="tab-audit"
              className={`tab-btn ${activeTab === "audit" ? "active" : ""}`}
              onClick={() => setActiveTab("audit")}
            >
              <FileCheck2 size={16} />
              Slice Audit &amp; Model Card
            </button>
          </nav>
        </div>
      </header>

      <main className="main-content">
        {error && activeTab !== "byo" && (
          <div className="verdict-banner RED">
            <div>
              <div className="verdict-title">Validation Bundle Unavailable</div>
              <p className="verdict-summary">{error}</p>
            </div>
          </div>
        )}

        {!loaded && !error && activeTab !== "byo" && (
          <div className="panel">
            <p style={{ margin: 0, color: "var(--ink-secondary)" }}>
              Loading SR 11-7 validation bundle and monitoring telemetry...
            </p>
          </div>
        )}

        {loaded && activeTab === "scorecard" && <ScorecardTab bundle={loaded.bundle} />}
        {activeTab === "byo" && <ByoAuditTab />}
        {loaded && activeTab === "triage" && <TriageTab sourceMode={loaded.source} />}
        {loaded && activeTab === "drift" && <DriftTab bundle={loaded.bundle} />}
        {loaded && activeTab === "audit" && <AuditTab bundle={loaded.bundle} />}
      </main>

      <footer className="footer">
        ModelGuard v{loaded?.bundle.project.version ?? "0.1.0"} · Built on public CFPB Consumer
        Complaint Database records · Non-representative sample caveat applies.
      </footer>
    </div>
  );
}

export default App;
