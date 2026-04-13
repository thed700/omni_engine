import { useState, useEffect, useCallback } from "react";
import { Activity, RefreshCw, AlertTriangle } from "lucide-react";
import { fetchDashboardData } from "./api/client";
import MarketCorrelation from "./components/MarketCorrelation";
import SegmentRisk from "./components/SegmentRisk";
import RetentionBudget from "./components/RetentionBudget";

const REFRESH_MS = 30_000;

function MetricBadge({ label, value, color = "#00d4ff" }) {
  return (
    <div style={{
      display: "flex", flexDirection: "column", gap: "2px",
      padding: "10px 18px",
      background: "rgba(0,212,255,0.05)",
      border: "1px solid rgba(0,212,255,0.15)",
      borderRadius: "6px",
    }}>
      <span style={{ fontSize: "11px", color: "#8b949e", textTransform: "uppercase", letterSpacing: "0.08em" }}>
        {label}
      </span>
      <span style={{ fontSize: "18px", fontWeight: 700, color, fontVariantNumeric: "tabular-nums" }}>
        {value}
      </span>
    </div>
  );
}

function LoadingScreen() {
  return (
    <div style={{
      display: "flex", flexDirection: "column", alignItems: "center",
      justifyContent: "center", height: "100vh",
      background: "#0d1117", color: "#8b949e", gap: "16px",
    }}>
      <Activity size={36} color="#00d4ff" style={{ animation: "pulse 1.5s infinite" }} />
      <p style={{ fontSize: "14px", letterSpacing: "0.1em" }}>
        LOADING INTELLIGENCE ENGINE...
      </p>
      <style>{`@keyframes pulse{0%,100%{opacity:1}50%{opacity:0.4}}`}</style>
    </div>
  );
}

function ErrorScreen({ message, onRetry }) {
  return (
    <div style={{
      display: "flex", flexDirection: "column", alignItems: "center",
      justifyContent: "center", height: "100vh",
      background: "#0d1117", color: "#f85149", gap: "16px",
    }}>
      <AlertTriangle size={36} />
      <p style={{ fontSize: "14px" }}>Failed to load dashboard data</p>
      <p style={{ fontSize: "12px", color: "#8b949e" }}>{message}</p>
      <button
        onClick={onRetry}
        style={{
          padding: "8px 20px", borderRadius: "6px", border: "1px solid #f85149",
          background: "transparent", color: "#f85149", cursor: "pointer",
          fontSize: "13px", fontFamily: "inherit",
        }}
      >
        Retry
      </button>
    </div>
  );
}

export default function App() {
  const [data, setData]       = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError]     = useState(null);
  const [lastUpdate, setLastUpdate] = useState(null);

  const load = useCallback(async () => {
    try {
      setError(null);
      const result = await fetchDashboardData();
      setData(result);
      setLastUpdate(new Date().toLocaleTimeString());
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
    const id = setInterval(load, REFRESH_MS);
    return () => clearInterval(id);
  }, [load]);

  if (loading) return <LoadingScreen />;
  if (error && !data) return <ErrorScreen message={error} onRetry={load} />;

  const m = data?.model_metrics || {};

  return (
    <div style={{
      minHeight: "100vh",
      background: "#0d1117",
      color: "#e6edf3",
      fontFamily: "'JetBrains Mono', 'Fira Code', 'Cascadia Code', monospace",
      padding: "24px",
      boxSizing: "border-box",
    }}>
      {/* ── Header ────────────────────────────────────────────── */}
      <header style={{
        display: "flex", justifyContent: "space-between", alignItems: "flex-start",
        marginBottom: "28px",
        paddingBottom: "20px",
        borderBottom: "1px solid #21262d",
      }}>
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: "10px", marginBottom: "6px" }}>
            <Activity size={20} color="#00d4ff" />
            <h1 style={{ margin: 0, fontSize: "18px", fontWeight: 700,
                         color: "#e6edf3", letterSpacing: "0.03em" }}>
              Omni-Financial &amp; Customer Intelligence Engine
            </h1>
          </div>
          <p style={{ margin: 0, fontSize: "11px", color: "#8b949e", letterSpacing: "0.06em" }}>
            GBM MARKET DATA · RFM SEGMENTATION · COX PH SURVIVAL · XGBOOST + SHAP
          </p>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "8px", fontSize: "11px", color: "#8b949e" }}>
          {lastUpdate && (
            <>
              <RefreshCw size={12} />
              <span>Updated {lastUpdate}</span>
            </>
          )}
        </div>
      </header>

      {/* ── KPI Metrics Row ───────────────────────────────────── */}
      <div style={{
        display: "flex", gap: "12px", flexWrap: "wrap", marginBottom: "24px",
      }}>
        <MetricBadge label="CV ROC-AUC"    value={m.oof_auc    ?? "—"} color="#3fb950" />
        <MetricBadge label="F-β(2) Score"  value={m.oof_fbeta2 ?? "—"} color="#3fb950" />
        <MetricBadge label="Avg Precision" value={m.oof_ap     ?? "—"} color="#d2a8ff" />
        <MetricBadge label="Threshold"     value={m.threshold  ?? "—"} color="#ffa657" />
        <MetricBadge label="Market Corr"   value={data?.market_correlation ?? "—"} color="#79c0ff" />
        <MetricBadge
          label="Customers at Risk"
          value={
            data?.segment_summary
              ? data.segment_summary
                  .filter(s => (s.avg_churn_prob ?? 0) > 0.5)
                  .reduce((a, b) => a + (b.n ?? 0), 0)
                  .toLocaleString()
              : "—"
          }
          color="#f85149"
        />
      </div>

      {/* ── Charts Grid ───────────────────────────────────────── */}
      <div style={{
        display: "grid",
        gridTemplateColumns: "1fr",
        gap: "20px",
      }}>
        {/* Full-width market chart */}
        <MarketCorrelation
          correlation={data?.market_correlation}
          segmentSummary={data?.segment_summary || []}
        />

        {/* Two-column lower row */}
        <div style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(480px, 1fr))",
          gap: "20px",
        }}>
          <SegmentRisk data={data?.revenue_at_risk || []} />
          <RetentionBudget
            priorities={data?.top_retention_priorities || []}
            segments={data?.segment_summary || []}
          />
        </div>
      </div>

      {/* ── Footer ────────────────────────────────────────────── */}
      <footer style={{
        marginTop: "32px", paddingTop: "16px",
        borderTop: "1px solid #21262d",
        fontSize: "11px", color: "#484f58",
        display: "flex", justifyContent: "space-between",
      }}>
        <span>Omni-Financial &amp; Customer Intelligence Engine v1.0.0</span>
        <span>GBM · RFM · Cox PH · XGBoost · SHAP · F-β(2)</span>
      </footer>
    </div>
  );
}
