"""
src/engines/strategist_engine.py
==================================
Engine 2 — The Strategist
--------------------------
1. RFM Scoring  → 5-bin quantile grid → segment labels
2. Cox Proportional Hazards model → predicts:
     - Churn hazard per customer
     - Median survival time (expected days until churn)
     - P(active) at 30 / 60 / 90 / 180 day horizons
3. Revenue-at-Risk per segment
"""
from __future__ import annotations

import logging
from typing import List

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.preprocessing import KBinsDiscretizer

logger = logging.getLogger(__name__)

# Cox covariates — must be present after feature merge
COX_COVARIATES = [
    "recency", "frequency", "monetary",
    "spending_rsi", "tx_volatility_30d",
    "spending_momentum_30d", "active_days_ratio",
]

RFM_SEGMENT_MAP = {
    (5, 5): "Champion",
    (5, 4): "Champion",
    (4, 5): "Loyal",
    (4, 4): "Loyal",
    (3, 5): "Potential Loyalist",
    (3, 4): "Potential Loyalist",
    (5, 3): "At Risk",
    (4, 3): "At Risk",
    (5, 2): "Can't Lose Them",
    (4, 2): "Can't Lose Them",
    (5, 1): "Can't Lose Them",
    (3, 3): "Needs Attention",
    (2, 3): "About to Sleep",
    (2, 2): "Hibernating",
    (2, 1): "Hibernating",
    (1, 5): "Promising",
    (1, 4): "Promising",
    (1, 3): "New Customer",
    (1, 2): "Lost",
    (1, 1): "Lost",
}


def _rfm_label(r: int, f: int) -> str:
    return RFM_SEGMENT_MAP.get((r, f), "Needs Attention")


class StrategistEngine:
    """
    Full RFM + Cox PH survival analysis pipeline.

    Parameters
    ----------
    tx_df        : transaction log  (customer_id, day, amount, ...)
    customers_df : customer profiles (customer_id, join_day, churned, churn_prob, ...)
    snapshot_day : observation cutoff day (default 730)
    penalizer    : Cox L2 regularization strength
    """

    def __init__(
        self,
        tx_df: pd.DataFrame,
        customers_df: pd.DataFrame,
        snapshot_day: int = 730,
        penalizer: float = 0.1,
    ):
        self.tx           = tx_df.copy()
        self.customers    = customers_df.copy()
        self.snapshot     = snapshot_day
        self.cox          = CoxPHFitter(penalizer=penalizer)
        self._fitted      = False

    # ─────────────────────────────────────────────
    # RFM
    # ─────────────────────────────────────────────

    def compute_rfm(self) -> pd.DataFrame:
        snap = self.snapshot
        rfm = (
            self.tx.groupby("customer_id")
            .agg(
                recency=  ("day", lambda x: snap - x.max()),
                frequency=("day", "count"),
                monetary= ("amount", "sum"),
            )
            .reset_index()
        )

        kbd_r = KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile")
        kbd_f = KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile")
        kbd_m = KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile")

        # Recency: lower = better → invert
        rfm["R"] = (5 - kbd_r.fit_transform(rfm[["recency"]]).flatten()).astype(int).clip(1, 5)
        rfm["F"] = (kbd_f.fit_transform(rfm[["frequency"]]).flatten() + 1).astype(int).clip(1, 5)
        rfm["M"] = (kbd_m.fit_transform(rfm[["monetary"]]).flatten()  + 1).astype(int).clip(1, 5)

        rfm["rfm_score"] = rfm["R"] * 100 + rfm["F"] * 10 + rfm["M"]
        rfm["rfm_composite"] = 0.35 * rfm["R"] + 0.35 * rfm["F"] + 0.30 * rfm["M"]
        rfm["rfm_label"] = rfm.apply(lambda row: _rfm_label(int(row["R"]), int(row["F"])), axis=1)
        rfm["avg_order_value"] = rfm["monetary"] / (rfm["frequency"] + 1e-9)

        logger.info("RFM distribution:\n%s", rfm["rfm_label"].value_counts().to_string())
        return rfm

    # ─────────────────────────────────────────────
    # Survival Analysis
    # ─────────────────────────────────────────────

    def fit_survival(
        self, rfm: pd.DataFrame, quant_features: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Fit Cox PH model, attach hazard + median survival predictions.

        Returns rfm DataFrame enriched with:
          churn_hazard, median_survival, survival_30d/60d/90d/180d
        """
        # Join all covariates
        available_covs = [c for c in COX_COVARIATES if c in quant_features.columns]
        merged = rfm.merge(
            self.customers[["customer_id", "churned", "join_day"]],
            on="customer_id",
            how="left",
        ).merge(
            quant_features[["customer_id"] + available_covs],
            on="customer_id",
            how="left",
        )

        merged["duration"] = (self.snapshot - merged["join_day"]).clip(lower=1)

        cox_cols = ["duration", "churned"] + available_covs
        cox_df   = merged[cox_cols].dropna().copy()

        # Z-score normalise covariates for Cox stability
        for col in available_covs:
            mu  = cox_df[col].mean()
            std = cox_df[col].std()
            cox_df[col] = (cox_df[col] - mu) / (std + 1e-9)

        self.cox.fit(cox_df, duration_col="duration", event_col="churned",
                     show_progress=False)
        self._fitted         = True
        self._available_covs = available_covs
        self._cox_mu         = merged[available_covs].mean()
        self._cox_std        = merged[available_covs].std()

        logger.info(
            "Cox PH fitted | C-index: %.4f\n%s",
            self.cox.concordance_index_,
            self.cox.summary[["coef", "exp(coef)", "p"]].to_string(),
        )

        # Predict on full merged set
        X_pred = merged[available_covs].fillna(0).copy()
        for col in available_covs:
            X_pred[col] = (X_pred[col] - self._cox_mu[col]) / (self._cox_std[col] + 1e-9)

        merged["churn_hazard"]    = self.cox.predict_partial_hazard(X_pred).values
        merged["median_survival"] = self.cox.predict_median(X_pred).values

        # Survival probabilities at fixed horizons
        sf = self.cox.predict_survival_function(X_pred)
        for horizon in [30, 60, 90, 180]:
            idx = sf.index.searchsorted(horizon, side="left")
            idx = min(idx, len(sf) - 1)
            merged[f"survival_{horizon}d"] = sf.iloc[idx].values

        merged["churn_risk_score"] = 1.0 - merged["survival_90d"].fillna(0.5)
        return merged

    # ─────────────────────────────────────────────
    # Revenue at Risk
    # ─────────────────────────────────────────────

    @staticmethod
    def revenue_at_risk_by_segment(survival_df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate Revenue-at-Risk per RFM segment."""
        df = survival_df.copy()
        df["ltv_proxy"] = df["monetary"] * (df["frequency"] / (df["recency"].clip(lower=1)) * 30)
        df["revenue_at_risk"] = df["ltv_proxy"] * df["churn_risk_score"]

        rar = (
            df.groupby("rfm_label")
            .agg(
                n_customers=          ("customer_id",    "count"),
                total_revenue_at_risk=("revenue_at_risk","sum"),
                avg_churn_risk=       ("churn_risk_score","mean"),
                avg_ltv_proxy=        ("ltv_proxy",       "mean"),
                median_survival_days= ("median_survival", "median"),
                total_ltv=            ("ltv_proxy",       "sum"),
            )
            .sort_values("total_revenue_at_risk", ascending=False)
            .reset_index()
        )
        return rar
