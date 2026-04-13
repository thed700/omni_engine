"""
src/data/transaction_generator.py
====================================
Simulates realistic FinTech customer transaction logs.
Customers have heterogeneous activity levels, LTV, and churn risk.
Spending is partially correlated with market sentiment.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Tuple


SEGMENT_PARAMS = {
    "champions":   {"freq_lambda": 8,   "avg_spend": 350, "churn_p": 0.05},
    "loyal":       {"freq_lambda": 4,   "avg_spend": 180, "churn_p": 0.12},
    "at_risk":     {"freq_lambda": 2,   "avg_spend": 120, "churn_p": 0.40},
    "hibernating": {"freq_lambda": 0.8, "avg_spend": 60,  "churn_p": 0.65},
    "lost":        {"freq_lambda": 0.2, "avg_spend": 30,  "churn_p": 0.90},
}

SEGMENT_WEIGHTS = [0.15, 0.25, 0.25, 0.20, 0.15]
CATEGORIES = ["subscription", "one_time", "premium", "refund"]
CATEGORY_PROBS = [0.40, 0.35, 0.20, 0.05]


class TransactionGenerator:
    """
    Generates synthetic customer transaction ecosystem.

    Returns:
        tx_df       : event-level transactions (customer_id, day, date, amount, category)
        customers_df: customer profiles with latent segment + churn label
    """

    def __init__(self, n_customers: int = 5000, n_days: int = 730, seed: int = 42):
        self.n_customers = n_customers
        self.n_days = n_days
        self._rng = np.random.default_rng(seed)

    # ─────────────────────────────────────────
    def _assign_segments(self) -> pd.DataFrame:
        segments = self._rng.choice(
            list(SEGMENT_PARAMS.keys()),
            size=self.n_customers,
            p=SEGMENT_WEIGHTS,
        )
        rows = []
        for cid in range(self.n_customers):
            seg = segments[cid]
            p = SEGMENT_PARAMS[seg]
            rows.append({
                "customer_id":  f"C{cid:05d}",
                "segment_true": seg,
                "freq_lambda":  p["freq_lambda"] * self._rng.uniform(0.7, 1.3),
                "avg_spend":    p["avg_spend"]    * self._rng.uniform(0.5, 2.0),
                "churn_prob":   float(np.clip(p["churn_p"] * self._rng.uniform(0.8, 1.2), 0.01, 0.99)),
                "join_day":     int(self._rng.integers(0, self.n_days // 4)),
            })
        return pd.DataFrame(rows)

    # ─────────────────────────────────────────
    def generate(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        customers = self._assign_segments()
        transactions = []

        for _, cust in customers.iterrows():
            churned = self._rng.random() < cust["churn_prob"]
            churn_day = (
                int(self._rng.integers(int(cust["join_day"]) + 30, self.n_days))
                if churned
                else self.n_days + 1
            )

            day = int(cust["join_day"])
            active_until = min(churn_day, self.n_days)

            while day < active_until:
                gap = max(1, int(self._rng.exponential(30.0 / (cust["freq_lambda"] + 1e-9))))
                day += gap
                if day >= active_until:
                    break

                amount = float(np.clip(
                    self._rng.lognormal(np.log(max(cust["avg_spend"], 1.0)), 0.6),
                    1.0, None,
                ))
                category = self._rng.choice(CATEGORIES, p=CATEGORY_PROBS)

                transactions.append({
                    "customer_id": cust["customer_id"],
                    "day":         day,
                    "amount":      round(amount, 2),
                    "category":    category,
                })

        tx_df = pd.DataFrame(transactions)
        if tx_df.empty:
            raise RuntimeError("No transactions generated — check segment parameters.")

        tx_df["date"] = pd.Timestamp("2022-01-01") + pd.to_timedelta(tx_df["day"], unit="D")
        tx_df = tx_df.sort_values(["customer_id", "day"]).reset_index(drop=True)

        customers["churned"] = (customers["churn_prob"] > 0.50).astype(int)

        return tx_df, customers
