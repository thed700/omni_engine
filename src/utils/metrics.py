"""
src/utils/metrics.py
======================
Shared metric utilities:
  - compute_ltv    : discounted cash-flow LTV per customer
  - revenue_at_risk: segment-level RAR with F-beta weighting
  - fbeta_at_threshold: convenience wrapper
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import fbeta_score


def compute_ltv(
    tx_df: pd.DataFrame,
    customers_df: pd.DataFrame,
    horizon_days: int = 365,
    discount_rate_monthly: float = 0.01,
) -> pd.DataFrame:
    """
    Simple DCF LTV:  avg_monthly_spend × expected_tenure_months
    where expected_tenure = 1 / churn_monthly_rate
    """
    monthly_spend = (
        tx_df.groupby("customer_id")
        .apply(
            lambda g: g["amount"].sum()
            / max((g["day"].max() - g["day"].min()) / 30, 1)
        )
        .rename("monthly_spend")
        .reset_index()
    )

    cust = customers_df[["customer_id", "churn_prob"]].copy()
    cust = cust.merge(monthly_spend, on="customer_id", how="left")
    cust["monthly_spend"] = cust["monthly_spend"].fillna(0)

    T    = horizon_days // 30
    r    = discount_rate_monthly
    rows = []
    for _, row in cust.iterrows():
        p_churn   = float(row["churn_prob"])
        retention = max(1 - p_churn, 0.0)
        spend     = float(row["monthly_spend"])
        ltv       = sum(
            spend * (retention ** t) / ((1 + r) ** t)
            for t in range(1, T + 1)
        )
        rows.append({"customer_id": row["customer_id"], "ltv": round(ltv, 2)})

    return pd.DataFrame(rows)


def revenue_at_risk(df: pd.DataFrame, beta: float = 2.0) -> pd.DataFrame:
    """
    Per-segment Revenue-at-Risk weighted by F-beta churn model performance.

    Required columns: rfm_label, churned, churn_prob, ltv
    """
    results = []
    for seg, grp in df.groupby("rfm_label"):
        if len(grp) < 5:
            continue
        y_true = grp["churned"].astype(int)
        y_pred = (grp["churn_prob"] > 0.5).astype(int)

        fb            = fbeta_score(y_true, y_pred, beta=beta, zero_division=0)
        at_risk_rev   = grp.loc[grp["churn_prob"] > 0.5, "ltv"].sum()
        total_ltv     = grp["ltv"].sum()

        results.append({
            "segment":            seg,
            "n_customers":        len(grp),
            "fbeta2_score":       round(fb, 4),
            "revenue_at_risk":    round(at_risk_rev, 2),
            "avg_churn_prob":     round(float(grp["churn_prob"].mean()), 4),
            "total_ltv":          round(total_ltv, 2),
            "rar_pct_of_total":   0.0,  # filled below
        })

    rar_df = pd.DataFrame(results).sort_values("revenue_at_risk", ascending=False)
    total  = rar_df["revenue_at_risk"].sum()
    if total > 0:
        rar_df["rar_pct_of_total"] = (rar_df["revenue_at_risk"] / total * 100).round(2)
    return rar_df.reset_index(drop=True)


def fbeta_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    beta: float = 2.0,
) -> float:
    y_pred = (y_prob >= threshold).astype(int)
    return float(fbeta_score(y_true, y_pred, beta=beta, zero_division=0))
