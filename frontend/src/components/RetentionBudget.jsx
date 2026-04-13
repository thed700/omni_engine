/**
 * RetentionBudget.jsx
 * Shows LTV-weighted retention budget allocation per segment,
 * with SHAP-informed top-priority action playbook.
 */
import { useState } from "react";
import {
  PieChart, Pie, Cell, Tooltip,
  ResponsiveContainer, Legend,
} from "recharts";
import { ChevronDown, ChevronRight, Zap } from "lucide-react";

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

const SEGMENT_COLORS = {
  "Champion":          "#3fb950",
  "Loyal":             "#79c0ff",
  "Can't Lose Them":   "#f85149",
  "At Risk":           "#ffa657",
  "Potential Loyalist":"#d2a8ff",
  "Needs Attention":   "#e3b341",
  "About to Sleep":    "#ff7b72",
  "Promising":         "#56d364",
  "New Customer":      "#58a6ff",
  "Hibernating":       "#8b949e",
  "Lost":              "#484f58",
};

function urgencyBadge(urgency) {
  const map = {
    CRITICAL: { bg: "#f8514922", color: "#f85149", border: "#f8514944" },
    HIGH:     { bg: "#ffa65722", color: "#ffa657", border: "#ffa65744" },
    MEDIUM:   { bg: "#e3b34122", color: "#e3b341", border: "#e3b34144" },
    LOW:      { bg: "#3fb95022", color: "#3fb950", border: "#3fb95044" },
  };
  const s = map[urgency] || map["LOW"];
  return (
    <span style={{
      padding: "1px 6px", borderRadius: "3px", fontSize: "10px",
      fontWeight: 600, letterSpacing: "0.05em",
      background: s.bg, color: s.color, border: `1px solid ${s.border}`,
    }}>
      {urgency}
    </span>
  );
}

function formatCurrency(v) {
  if (!v) return "$0";
  if (v >= 1_000_000) return `$${(v / 1_000_000).toFixed(1)}M`;
  if (v >= 1_000)     return `$${(v / 1_000).toFixed(0)}K`;
  return `$${parseFloat(v).toFixed(0)}`;
}

// Aggregate budget by segment
function aggregateBySegment(priorities) {
  const map = {};
  for (const p of priorities) {
    const seg = p.segment || "Unknown";
    if (!map[seg]) {
      map[seg] = { segment: seg, total_budget: 0, urgency: p.urgency,
                   count: 0, action: p.action, full_playbook: p.full_playbook || [] };
    }
    map[seg].total_budget += parseFloat(p.retention_budget || 0);
    map[seg].count++;
  }
  return Object.values(map).sort((a, b) => b.total_budget - a.total_budget);
}

const PieTooltip = ({ active, payload }) => {
  if (!active || !payload?.length) return null;
  const d = payload[0].payload;
  return (
    <div style={{
      background: "#1c2128", border: "1px solid #30363d",
      borderRadius: "6px", padding: "10px 14px", fontSize: "12px",
    }}>
      <p style={{ margin: "0 0 4px", fontWeight: 600, color: "#e6edf3" }}>{d.segment}</p>
      <p style={{ margin: 0, color: "#8b949e" }}>
        Budget: <span style={{ color: "#ffa657" }}>{formatCurrency(d.total_budget)}</span>
      </p>
      <p style={{ margin: "2px 0 0", color: "#8b949e" }}>
        Customers: <span style={{ color: "#e6edf3" }}>{d.count}</span>
      </p>
    </div>
  );
};

function PlaybookRow({ item }) {
  const [open, setOpen] = useState(false);
  const playbook = item.full_playbook || (item.action ? [item.action] : []);

  return (
    <div style={{
      borderBottom: "1px solid #21262d", paddingBottom: "10px", marginBottom: "10px",
    }}>
      <div
        onClick={() => setOpen(o => !o)}
        style={{ display: "flex", justifyContent: "space-between",
                 alignItems: "center", cursor: "pointer", userSelect: "none" }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
          <span style={{
            width: "10px", height: "10px", borderRadius: "2px", flexShrink: 0,
            background: SEGMENT_COLORS[item.segment] || "#8b949e",
          }} />
          <span style={{ fontSize: "13px", color: "#e6edf3" }}>{item.segment}</span>
          {urgencyBadge(item.urgency)}
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
          <span style={{ fontSize: "13px", color: "#ffa657", fontVariantNumeric: "tabular-nums" }}>
            {formatCurrency(item.total_budget)}
          </span>
          {open ? <ChevronDown size={14} color="#8b949e" /> : <ChevronRight size={14} color="#8b949e" />}
        </div>
      </div>

      {open && playbook.length > 0 && (
        <ul style={{ margin: "10px 0 0 18px", padding: 0, listStyle: "none" }}>
          {playbook.map((action, i) => (
            <li key={i} style={{
              display: "flex", gap: "8px", alignItems: "flex-start",
              marginBottom: "6px", fontSize: "12px", color: "#8b949e", lineHeight: "1.5",
            }}>
              <Zap size={12} color="#00d4ff" style={{ flexShrink: 0, marginTop: "2px" }} />
              <span>{action}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export default function RetentionBudget({ priorities, segments }) {
  const bySegment = aggregateBySegment(priorities);
  const totalBudget = bySegment.reduce((s, r) => s + r.total_budget, 0);
  const pieData     = bySegment.slice(0, 8);   // top 8 for pie readability

  return (
    <div style={CARD}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center",
                    marginBottom: "16px" }}>
        <p style={{ ...TITLE, marginBottom: 0 }}>Retention Budget — LTV Prioritised</p>
        <span style={{ fontSize: "13px", color: "#ffa657", fontVariantNumeric: "tabular-nums" }}>
          Total: {formatCurrency(totalBudget)}
        </span>
      </div>

      {/* Pie chart */}
      {pieData.length > 0 ? (
        <ResponsiveContainer width="100%" height={200}>
          <PieChart>
            <Pie
              data={pieData}
              dataKey="total_budget"
              nameKey="segment"
              cx="50%" cy="50%"
              innerRadius={55} outerRadius={85}
              paddingAngle={2}
            >
              {pieData.map((entry, i) => (
                <Cell
                  key={i}
                  fill={SEGMENT_COLORS[entry.segment] || "#8b949e"}
                  stroke="transparent"
                />
              ))}
            </Pie>
            <Tooltip content={<PieTooltip />} />
            <Legend
              iconType="square" iconSize={9}
              formatter={v => <span style={{ fontSize: "11px", color: "#8b949e" }}>{v}</span>}
              wrapperStyle={{ paddingTop: "8px" }}
            />
          </PieChart>
        </ResponsiveContainer>
      ) : (
        <div style={{ height: "200px", display: "flex", alignItems: "center",
                      justifyContent: "center", color: "#484f58", fontSize: "13px" }}>
          No budget data available
        </div>
      )}

      {/* Playbook list */}
      <div style={{ marginTop: "16px", maxHeight: "260px", overflowY: "auto" }}>
        {bySegment.length > 0 ? (
          bySegment.map(item => (
            <PlaybookRow key={item.segment} item={item} />
          ))
        ) : (
          <p style={{ color: "#484f58", fontSize: "13px", textAlign: "center" }}>
            Run pipeline to see retention strategies
          </p>
        )}
      </div>
    </div>
  );
}
