"""
main.py
========
Omni-Financial & Customer Intelligence Engine
Entry point — orchestrates all 3 engines end-to-end and writes
all outputs consumed by both the Dash and React dashboards.

Usage:
    python main.py
    python main.py --fast     # smaller dataset for dev iteration
    python main.py --dash     # run pipeline then launch Dash server
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ── path setup so src/ is importable without pip install ─────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from data.market_generator import GBMConfig, MarketDataGenerator
from data.transaction_generator import TransactionGenerator
from engines.quant_engine import QuantEngine
from engines.strategist_engine import StrategistEngine
from engines.brain_engine import BrainEngine, compute_ltv
from utils.metrics import revenue_at_risk
from utils.logger import get_logger

log = get_logger("omni_engine")

OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)
(ROOT / "logs").mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Omni-Financial & Customer Intelligence Engine")
    p.add_argument("--fast",  action="store_true", help="Use reduced dataset (dev mode)")
    p.add_argument("--dash",  action="store_true", help="Launch Dash server after pipeline")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────
def main() -> None:
    args = parse_args()

    # n_customers ni 1000 dan 2000 ga oshirdik
    n_customers = 2000 if args.fast else 5000
    # n_days ni 365 dan 450 ga oshirdik (Survival model uchun muhim)
    n_days      = 450  if args.fast else 730
    n_steps     = 252  if args.fast else 504

    log.info("=" * 65)
    log.info("  Omni-Financial & Customer Intelligence Engine  —  START")
    log.info("  mode=%s | customers=%d | days=%d",
             "FAST" if args.fast else "FULL", n_customers, n_days)
    log.info("=" * 65)

    # ── LAYER 0: DATA GENERATION ──────────────────────────────────
    log.info("[1/7] Generating synthetic GBM market data ...")
    market_gen = MarketDataGenerator(
        cfg=GBMConfig(mu=0.15, sigma=0.30, S0=100.0),
        assets=["AAPL", "MSFT", "BTC", "ETH"],
        seed=42,
    )
    market_df = market_gen.generate(n_steps=n_steps)
    market_df.to_parquet(OUTPUTS / "market_data.parquet", index=False)
    log.info("    market_data.parquet → %s rows", len(market_df))

    log.info("[2/7] Generating customer transaction ecosystem ...")
    tx_gen = TransactionGenerator(n_customers=n_customers, n_days=n_days, seed=42)
    tx_df, customers_df = tx_gen.generate()
    tx_df.to_parquet(OUTPUTS / "transactions.parquet", index=False)
    customers_df.to_parquet(OUTPUTS / "customers.parquet", index=False)
    log.info("    transactions.parquet → %s rows | customers.parquet → %s rows",
             len(tx_df), len(customers_df))

    # ── ENGINE 1: THE QUANT ───────────────────────────────────────
    log.info("[3/7] Engine 1 — The Quant: computing 40+ technical indicators ...")
    quant          = QuantEngine(tx_df)
    quant_features = quant.compute_customer_features()
    quant_features.to_parquet(OUTPUTS / "quant_features.parquet", index=False)
    log.info("    quant_features.parquet → %d customers × %d features",
             len(quant_features), quant_features.shape[1])

    # ── ENGINE 2: THE STRATEGIST ──────────────────────────────────
    log.info("[4/7] Engine 2 — The Strategist: RFM segmentation + Cox PH survival ...")
    strategist  = StrategistEngine(tx_df, customers_df, snapshot_day=n_days)
    rfm_df      = strategist.compute_rfm()
    survival_df = strategist.fit_survival(rfm_df, quant_features)

    survival_df.to_parquet(OUTPUTS / "survival_rfm.parquet", index=False)
    log.info("    survival_rfm.parquet → %d customers", len(survival_df))
    log.info("    Cox summary:\n%s",
             strategist.cox.summary[["coef", "exp(coef)", "p"]].to_string())

    # ── ENGINE 3: THE BRAIN ───────────────────────────────────────
    log.info("[5/7] Engine 3 — The Brain: XGBoost churn prediction + SHAP ...")
    brain              = BrainEngine()
    merged             = survival_df.merge(quant_features, on="customer_id", how="inner")
    X, y, feat_cols    = brain.prepare_features(merged)
    metrics            = brain.train(X, y)
    log.info("    CV AUC: %s | AP: %s | F-beta(2): %s | threshold: %s",
             metrics["oof_auc"], metrics["oof_ap"],
             metrics["oof_fbeta2"], metrics["threshold"])

    shap_df            = brain.predict_with_shap(X)
    merged["churn_prob"]       = shap_df["churn_prob"].values
    merged["top_shap_drivers"] = shap_df["top_shap_drivers"].values

    # ── LTV & REVENUE-AT-RISK ─────────────────────────────────────
    log.info("[6/7] Computing LTV and Revenue-at-Risk per segment ...")
    ltv_df = compute_ltv(
        tx_df=tx_df,
        customers_df=customers_df,
        churn_probs=shap_df["churn_prob"].set_axis(X.index),
        horizon_days=365,
    )
    merged = merged.merge(ltv_df, on="customer_id", how="left")
    merged["ltv"] = merged["ltv"].fillna(0)

    rar_df = revenue_at_risk(merged, beta=2.0)
    rar_df.to_csv(OUTPUTS / "revenue_at_risk.csv", index=False)
    log.info("\n%s", rar_df.to_string(index=False))

    # Revenue-at-risk from strategist (survival-weighted)
    rar_survival = StrategistEngine.revenue_at_risk_by_segment(survival_df)
    rar_survival.to_csv(OUTPUTS / "revenue_at_risk_survival.csv", index=False)

    # ── RETENTION STRATEGIES ──────────────────────────────────────
    log.info("[7/7] Generating per-customer retention strategies ...")
    retention_plans = []
    for _, row in merged.iterrows():
        plan = brain.retention_strategy(
            segment=row.get("rfm_label", "Needs Attention"),
            churn_prob=row["churn_prob"],
            ltv=row.get("ltv", 0.0),
            shap_drivers=row.get("top_shap_drivers", ""),
        )
        plan["customer_id"] = row["customer_id"]
        retention_plans.append(plan)

    retention_df = pd.DataFrame(retention_plans)
    retention_df.to_parquet(OUTPUTS / "retention_strategies.parquet", index=False)

    # ── MARKET CORRELATION ────────────────────────────────────────
    daily_spend = tx_df.groupby("day")["amount"].sum().reset_index()
    btc_close   = (
        market_df[market_df["asset"] == "BTC"][["date", "close"]]
        .assign(day=lambda d: (d["date"] - pd.Timestamp("2022-01-01")).dt.days)
    )
    corr_df      = daily_spend.merge(btc_close[["day", "close"]], on="day", how="inner")
    market_corr  = float(corr_df["amount"].corr(corr_df["close"]))
    log.info("Market (BTC) vs Customer Spending correlation: %.4f", market_corr)

    # ── DASHBOARD JSON ────────────────────────────────────────────
    segment_summary = (
        merged.groupby("rfm_label")
        .agg(
            n=             ("customer_id", "count"),
            avg_churn_prob=("churn_prob",  "mean"),
            total_ltv=     ("ltv",         "sum"),
            avg_ltv=       ("ltv",         "mean"),
        )
        .reset_index()
        .rename(columns={"rfm_label": "segment"})
    )

    dashboard_data = {
        "model_metrics":          metrics,
        "market_correlation":     round(market_corr, 4),
        "revenue_at_risk":        rar_df.to_dict(orient="records"),
        "segment_summary":        segment_summary.to_dict(orient="records"),
        "top_retention_priorities": (
            retention_df
            .sort_values("retention_budget", ascending=False)
            .head(50)
            .to_dict(orient="records")
        ),
    }

    with open(OUTPUTS / "dashboard_data.json", "w") as f:
        json.dump(dashboard_data, f, indent=2, default=str)

    log.info("=" * 65)
    log.info("  Pipeline complete.  All outputs written to ./outputs/")
    log.info("  Files: market_data | transactions | customers |")
    log.info("         quant_features | survival_rfm |")
    log.info("         revenue_at_risk | retention_strategies |")
    log.info("         dashboard_data.json")
    log.info("=" * 65)

    if args.dash:
        log.info("Launching Dash server → http://localhost:8050")
        from dashboard.app import create_app
        app = create_app()
        app.run(debug=False, host="0.0.0.0", port=8050)


if __name__ == "__main__":
    main()
