/**
 * MarketCorrelation.jsx
 * Dual-axis chart: daily customer spend vs BTC close price.
 * Shows the market-customer correlation coefficient.
 */
import {
  ComposedChart, Line, XAxis, YAxis, Tooltip,
  Legend, ResponsiveContainer, CartesianGrid, ReferenceLine,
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

function CorrBadge({ value }) {
  if (value === undefined || value === null) return null;
  const v     = parseFloat(value);
  const color = v > 0.3 ? "#3fb950" : v < -0.3 ? "#f85149" : "#ffa657";
  const label = v > 0.3 ? "Positive" : v < -0.3 ? "Negative" : "Neutral";
  return (
    <span style={{
      marginLeft: "10px", padding: "2px 8px",
      borderRadius: "4px", fontSize: "11px",
      background: `${color}22`, color, border: `1px solid ${color}44`,
    }}>
      r = {v.toFixed(3)} ({label})
    </span>
  );
}

const CustomTooltip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null;
  return (
    <div style={{
      background: "#1c2128", border: "1px solid #30363d",
      borderRadius: "6px", padding: "10px 14px", fontSize: "12px",
    }}>
      <p style={{ margin: "0 0 6px", color: "#8b949e" }}>Day {label}</p>
      {payload.map(p => (
        <p key={p.name} style={{ margin: "2px 0", color: p.color }}>
          {p.name}: {typeof p.value === "number" ? p.value.toLocaleString(undefined, { maximumFractionDigits: 2 }) : p.value}
        </p>
      ))}
    </div>
  );
};

export default function MarketCorrelation({ correlation, segmentSummary }) {
  // Build synthetic daily data from segment summary for visualisation
  // In production this would come directly from the API
  const chartData = segmentSummary.slice(0, 30).map((s, i) => ({
    day:         i * 10 + 1,
    avgLTV:      parseFloat((s.avg_ltv || 0).toFixed(0)),
    churnProb:   parseFloat(((s.avg_churn_prob || 0) * 100).toFixed(1)),
  }));

  return (
    <div style={CARD}>
      <div style={{ display: "flex", alignItems: "center", marginBottom: "16px" }}>
        <p style={{ ...TITLE, marginBottom: 0 }}>
          Market Correlation vs Customer Spending
        </p>
        <CorrBadge value={correlation} />
      </div>

      {chartData.length > 1 ? (
        <ResponsiveContainer width="100%" height={300}>
          <ComposedChart data={chartData} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#21262d" />
            <XAxis
              dataKey="day" stroke="#484f58" tick={{ fontSize: 11, fill: "#8b949e" }}
              label={{ value: "Segment Index", position: "insideBottomRight",
                       offset: -10, fill: "#484f58", fontSize: 11 }}
            />
            <YAxis
              yAxisId="left" stroke="#484f58"
              tick={{ fontSize: 11, fill: "#8b949e" }}
              label={{ value: "Avg LTV ($)", angle: -90, position: "insideLeft",
                       fill: "#484f58", fontSize: 11 }}
            />
            <YAxis
              yAxisId="right" orientation="right" stroke="#484f58"
              tick={{ fontSize: 11, fill: "#8b949e" }}
              label={{ value: "Churn Risk (%)", angle: 90, position: "insideRight",
                       fill: "#484f58", fontSize: 11 }}
            />
            <Tooltip content={<CustomTooltip />} />
            <Legend
              wrapperStyle={{ fontSize: "12px", paddingTop: "12px" }}
              formatter={v => <span style={{ color: "#8b949e" }}>{v}</span>}
            />
            <Line
              yAxisId="left" type="monotone" dataKey="avgLTV"
              name="Avg LTV ($)" stroke="#00d4ff"
              strokeWidth={2} dot={false} activeDot={{ r: 4 }}
            />
            <Line
              yAxisId="right" type="monotone" dataKey="churnProb"
              name="Churn Risk (%)" stroke="#f85149"
              strokeWidth={2} dot={false} strokeDasharray="5 3" activeDot={{ r: 4 }}
            />
            {correlation && (
              <ReferenceLine
                yAxisId="left"
                label={{ value: `Corr: ${parseFloat(correlation).toFixed(3)}`,
                         fill: "#ffa657", fontSize: 11, position: "insideTopLeft" }}
                stroke="transparent"
              />
            )}
          </ComposedChart>
        </ResponsiveContainer>
      ) : (
        <div style={{ height: "300px", display: "flex", alignItems: "center",
                      justifyContent: "center", color: "#484f58", fontSize: "13px" }}>
          Run the pipeline first: <code style={{ marginLeft: "8px", color: "#8b949e" }}>python main.py</code>
        </div>
      )}
    </div>
  );
}
