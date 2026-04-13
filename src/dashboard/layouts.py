"""
src/dashboard/layouts.py
==========================
Plotly Dash layout builder.
"""
from dash import dcc, html


DARK_BG   = "#0d1117"
CARD_BG   = "#161b22"
ACCENT    = "#00d4ff"
TEXT      = "#e6edf3"
SUBTLE    = "#8b949e"


def _card(title: str, chart_id: str) -> html.Div:
    return html.Div(
        style={
            "background": CARD_BG,
            "borderRadius": "8px",
            "padding": "16px",
            "border": f"1px solid #30363d",
        },
        children=[
            html.H3(title, style={"color": ACCENT, "margin": "0 0 12px", "fontSize": "14px",
                                   "letterSpacing": "0.08em", "textTransform": "uppercase"}),
            dcc.Graph(id=chart_id, style={"height": "380px"}, config={"displayModeBar": False}),
        ],
    )


def build_layout() -> html.Div:
    return html.Div(
        style={"background": DARK_BG, "minHeight": "100vh", "padding": "24px",
               "fontFamily": "'JetBrains Mono', 'Fira Code', monospace", "color": TEXT},
        children=[
            # Header
            html.Div(
                style={"marginBottom": "28px", "borderBottom": f"1px solid #30363d",
                       "paddingBottom": "16px"},
                children=[
                    html.H1(
                        "Omni-Financial & Customer Intelligence Engine",
                        style={"color": ACCENT, "margin": 0, "fontSize": "22px",
                               "fontWeight": 700, "letterSpacing": "0.04em"},
                    ),
                    html.P(
                        "GBM Market Data · RFM Segmentation · Cox PH Survival · XGBoost + SHAP",
                        style={"color": SUBTLE, "margin": "6px 0 0", "fontSize": "12px"},
                    ),
                ],
            ),

            # Charts grid
            html.Div(
                style={"display": "grid", "gridTemplateColumns": "1fr 1fr",
                       "gap": "20px", "gridTemplateRows": "auto auto"},
                children=[
                    html.Div(
                        style={"gridColumn": "1 / -1"},
                        children=[_card("Market Correlation vs Customer Spending", "market-corr-chart")],
                    ),
                    _card("Segment Revenue-at-Risk (F-β Weighted)", "rar-chart"),
                    _card("Retention Budget by LTV Priority",        "retention-chart"),
                ],
            ),

            # Auto-refresh
            dcc.Interval(id="interval-refresh", interval=30_000, n_intervals=0),
        ],
    )
