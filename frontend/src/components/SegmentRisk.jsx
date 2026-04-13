/**
 * SegmentRisk.jsx
 * Horizontal bar chart: Revenue-at-Risk per RFM segment.
 * Coloured by average churn probability (F-beta weighted).
 */
import {
  BarChart, Bar, XAxis, YAxis, Tooltip,
  ResponsiveContainer, CartesianGrid, Cell,
} from "recharts";

const CARD = {
  background: "#161b22",
  border: "1px solid #30363d",
  borderRadius: "8px",
  padding: "20px",
};

const TITLE = {
  fontSize: "12px",
  fontWeight: 600,
  color: "#00d4ff",
  textTransform: "uppercase",
  letterSpacing: "0.08em",
  marginBottom: "16px",
};

function churnColor(prob) {
  if (prob > 0.65) return "#f85149";
  if (prob > 0.40) return "#ffa657";
  if (prob > 0.20) return "#e3b341";
  return "#3fb950";
}

function formatCurrency(v) {
  if (v >= 1_000_000) return `$${(v / 1_000_000).toFixed(1)}M`;
  if (v >= 1_000)     return `$${(v / 1_000).toFixed(0)}K`;
  return `$${v.toFixed(0)}`;
}

const CustomTooltip = ({ active, payload }) => {
  if (!active || !payload?.length) return null;
  const d = payload[0].payload;
  return (
    <div style={{
      background: "#1c2128", border: "1px solid #30363d",
      borderRadius: "6px", padding: "10px 14px", fontSize: "12px", minWidth: "180px",
    }}>
      <p style={{ margin: "0 0 8px", fontWeight: 600, color: "#e6edf3" }}>{d.segment}</p>
      <p style={{ margin: "2px 0", color: "#8b949e" }}>
        Revenue at Risk: <span style={{ color: "#ffa657" }}>{formatCurrency(d.revenue_at_risk)}</span>
      </p>
      <p style={{ margin: "2px 0", color: "#8b949e" }}>
        Avg Churn Prob: <span style={{ color: churnColor(d.avg_churn_prob) }}>
          {(d.avg_churn_prob * 100).toFixed(1)}%
        </span>
      </p>
      <p style={{ margin: "2px 0", color: "#8b949e" }}>
        Customers: <span style={{ color: "#e6edf3" }}>{d.n_customers?.toLocaleString()}</span>
      </p>
      <p style={{ margin: "2px 0", color: "#8b949e" }}>
        F-β(2): <span style={{ color: "#d2a8ff" }}>{d.fbeta2_score}</span>
      </p>
      {d.rar_pct_of_total != null && (
        <p style={{ margin: "2px 0", color: "#8b949e" }}>
          % of Total RAR: <span style={{ color: "#79c0ff" }}>{d.rar_pct_of_total}%</span>
        </p>
      )}
    </div>
  );
};

export default function SegmentRisk({ data }) {
  const sorted = [...(data || [])].sort((a, b) => b.revenue_at_risk - a.revenue_at_risk);

  return (
    <div style={CARD}>
      <p style={TITLE}>Segment Revenue-at-Risk — F-β Weighted (90-day)</p>

      {sorted.length > 0 ? (
        <ResponsiveContainer width="100%" height={360}>
          <BarChart
            data={sorted}
            layout="vertical"
            margin={{ top: 5, right: 40, left: 10, bottom: 5 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="#21262d" horizontal={false} />
            <XAxis
              type="number"
              stroke="#484f58"
              tick={{ fontSize: 10, fill: "#8b949e" }}
              tickFormatter={formatCurrency}
            />
            <YAxis
              type="category"
              dataKey="segment"
              width={120}
              stroke="#484f58"
              tick={{ fontSize: 11, fill: "#8b949e" }}
            />
            <Tooltip content={<CustomTooltip />} cursor={{ fill: "rgba(255,255,255,0.03)" }} />
            <Bar dataKey="revenue_at_risk" name="Revenue at Risk" radius={[0, 4, 4, 0]}>
              {sorted.map((entry, i) => (
                <Cell key={i} fill={churnColor(entry.avg_churn_prob)} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      ) : (
        <div style={{ height: "360px", display: "flex", alignItems: "center",
                      justifyContent: "center", color: "#484f58", fontSize: "13px" }}>
          No segment data available
        </div>
      )}

      {/* Legend */}
      <div style={{ display: "flex", gap: "16px", marginTop: "12px",
                    fontSize: "11px", color: "#8b949e" }}>
        {[
          { color: "#f85149", label: "Critical >65%" },
          { color: "#ffa657", label: "High 40–65%" },
          { color: "#e3b341", label: "Medium 20–40%" },
          { color: "#3fb950", label: "Low <20%" },
        ].map(({ color, label }) => (
          <span key={label} style={{ display: "flex", alignItems: "center", gap: "4px" }}>
            <span style={{ width: "10px", height: "10px", borderRadius: "2px",
                           background: color, display: "inline-block" }} />
            {label}
          </span>
        ))}
      </div>
    </div>
  );
}
