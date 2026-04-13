"""
src/dashboard/app.py
======================
Plotly Dash backend.
Serves the executive intelligence dashboard and a JSON API
consumed by the React frontend.

Run:  python src/dashboard/app.py
      → http://localhost:8050
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from dash import Dash, dcc, html, Input, Output
from flask import jsonify

from .layouts import build_layout

OUTPUTS_DIR = Path("outputs")


def _load(filename: str):
    path = OUTPUTS_DIR / filename
    if not path.exists():
        return None
    if filename.endswith(".parquet"):
        return pd.read_parquet(path)
    if filename.endswith(".csv"):
        return pd.read_csv(path)
    if filename.endswith(".json"):
        with open(path) as f:
            return json.load(f)
    return None


def create_app() -> Dash:
    app = Dash(
        __name__,
        title="Omni-Financial & Customer Intelligence Engine",
        meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
    )
    app.layout = build_layout()

    # ── REST endpoint for React frontend ──────────────────────────────
    @app.server.route("/api/dashboard")
    def api_dashboard():
        data = _load("dashboard_data.json") or {}
        return jsonify(data)

    # ── Market Correlation Chart ───────────────────────────────────────
    @app.callback(
        Output("market-corr-chart", "figure"),
        Input("interval-refresh", "n_intervals"),
    )
    def update_market_chart(_):
        market_df = _load("market_data.parquet")
        tx_df     = _load("transactions.parquet")
        if market_df is None or tx_df is None:
            return go.Figure()

        daily_spend = tx_df.groupby("day")["amount"].sum().reset_index()
        btc = market_df[market_df["asset"] == "BTC"][["date", "close"]].copy()
        btc["day"] = (btc["date"] - pd.Timestamp("2022-01-01")).dt.days
        merged = daily_spend.merge(btc[["day", "close"]], on="day", how="inner")

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=merged["day"], y=merged["amount"],
            name="Daily Customer Spend ($)",
            line=dict(color="#00d4ff", width=1.5),
            yaxis="y1",
        ))
        fig.add_trace(go.Scatter(
            x=merged["day"], y=merged["close"],
            name="BTC Close Price",
            line=dict(color="#f7931a", width=1.5, dash="dot"),
            yaxis="y2",
        ))
        corr = merged["amount"].corr(merged["close"])
        fig.update_layout(
            title=f"Market vs Customer Spending Correlation  (r = {corr:.3f})",
            paper_bgcolor="#0d1117",
            plot_bgcolor="#0d1117",
            font=dict(color="#e6edf3"),
            yaxis=dict(title="Daily Spend ($)", showgrid=False),
            yaxis2=dict(title="BTC Price", overlaying="y", side="right", showgrid=False),
            legend=dict(x=0.01, y=0.99),
            margin=dict(l=60, r=60, t=50, b=40),
        )
        return fig

    # ── Revenue-at-Risk Bar Chart ──────────────────────────────────────
    @app.callback(
        Output("rar-chart", "figure"),
        Input("interval-refresh", "n_intervals"),
    )
    def update_rar_chart(_):
        rar_df = _load("revenue_at_risk.csv")
        if rar_df is None:
            return go.Figure()

        fig = px.bar(
            rar_df.sort_values("revenue_at_risk"),
            x="revenue_at_risk", y="segment",
            orientation="h",
            color="avg_churn_prob",
            color_continuous_scale="Reds",
            labels={"revenue_at_risk": "Revenue at Risk ($)", "segment": "Segment"},
            title="Segment Revenue-at-Risk (90-day horizon)",
        )
        fig.update_layout(
            paper_bgcolor="#0d1117",
            plot_bgcolor="#0d1117",
            font=dict(color="#e6edf3"),
            margin=dict(l=160, r=40, t=50, b=40),
            coloraxis_showscale=True,
        )
        return fig

    # ── Retention Budget Chart ─────────────────────────────────────────
    @app.callback(
        Output("retention-chart", "figure"),
        Input("interval-refresh", "n_intervals"),
    )
    def update_retention_chart(_):
        data = _load("dashboard_data.json")
        if data is None:
            return go.Figure()

        plans = pd.DataFrame(data.get("top_retention_priorities", []))
        if plans.empty or "retention_budget" not in plans.columns:
            return go.Figure()

        top = (
            plans.groupby("segment")["retention_budget"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )

        fig = px.treemap(
            top,
            path=["segment"],
            values="retention_budget",
            color="retention_budget",
            color_continuous_scale="Teal",
            title="Prioritised Retention Budget by Segment (LTV-weighted)",
        )
        fig.update_layout(
            paper_bgcolor="#0d1117",
            font=dict(color="#e6edf3"),
            margin=dict(l=20, r=20, t=50, b=20),
        )
        return fig

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(debug=False, host="0.0.0.0", port=8050)
