"""
tests/test_strategist_engine.py
=================================
Unit tests for Engine 2 — The Strategist (RFM + Cox PH Survival).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from engines.strategist_engine import StrategistEngine, _rfm_label


# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────

@pytest.fixture
def synthetic_ecosystem():
    """Returns (tx_df, customers_df, quant_features) with enough rows for Cox PH."""
    rng = np.random.default_rng(42)
    N   = 300

    customers_df = pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(N)],
        "segment_true": rng.choice(["champions", "loyal", "at_risk", "hibernating", "lost"], N),
        "freq_lambda":  rng.uniform(0.5, 8.0, N),
        "avg_spend":    rng.uniform(30, 400, N),
        "churn_prob":   rng.uniform(0.05, 0.90, N),
        "join_day":     rng.integers(0, 180, N),
        "churned":      rng.integers(0, 2, N),
    })

    rows = []
    for _, c in customers_df.iterrows():
        n_tx = max(5, int(rng.integers(20, 80)))
        days = np.sort(rng.integers(int(c["join_day"]) + 1, 730, n_tx))
        for d in days:
            rows.append({
                "customer_id": c["customer_id"],
                "day":         int(d),
                "amount":      float(rng.lognormal(np.log(c["avg_spend"]), 0.5)),
                "category":    rng.choice(["subscription", "one_time", "premium", "refund"]),
            })
    tx_df = pd.DataFrame(rows)

    # Minimal quant features
    cids = customers_df["customer_id"].tolist()
    quant_features = pd.DataFrame({
        "customer_id":         cids,
        "spending_rsi":        rng.uniform(20, 80, N),
        "tx_volatility_30d":   rng.uniform(0.5, 50, N),
        "spending_momentum_30d": rng.normal(0, 10, N),
        "active_days_ratio":   rng.uniform(0.1, 0.9, N),
    })

    return tx_df, customers_df, quant_features


# ─────────────────────────────────────────────
# RFM label mapping tests
# ─────────────────────────────────────────────

class TestRFMLabelMapping:
    def test_high_r_high_f_is_champion(self):
        assert _rfm_label(5, 5) == "Champion"

    def test_high_r_high_f_4_5_is_loyal(self):
        assert _rfm_label(4, 5) == "Loyal"

    def test_low_r_low_f_is_lost(self):
        assert _rfm_label(1, 1) == "Lost"

    def test_high_r_low_f_cant_lose(self):
        assert _rfm_label(5, 2) == "Can't Lose Them"

    def test_unknown_combo_defaults_to_needs_attention(self):
        # (3,3) should map to Needs Attention
        assert _rfm_label(3, 3) == "Needs Attention"


# ─────────────────────────────────────────────
# RFM compute tests
# ─────────────────────────────────────────────

class TestComputeRFM:
    def test_rfm_has_expected_columns(self, synthetic_ecosystem):
        tx_df, customers_df, _ = synthetic_ecosystem
        eng = StrategistEngine(tx_df, customers_df, snapshot_day=730)
        rfm = eng.compute_rfm()
        for col in ["customer_id", "recency", "frequency", "monetary",
                    "R", "F", "M", "rfm_score", "rfm_label", "rfm_composite"]:
            assert col in rfm.columns, f"Missing column: {col}"

    def test_rfm_scores_in_range(self, synthetic_ecosystem):
        tx_df, customers_df, _ = synthetic_ecosystem
        eng = StrategistEngine(tx_df, customers_df, snapshot_day=730)
        rfm = eng.compute_rfm()
        assert rfm["R"].between(1, 5).all(), "R scores out of [1,5]"
        assert rfm["F"].between(1, 5).all(), "F scores out of [1,5]"
        assert rfm["M"].between(1, 5).all(), "M scores out of [1,5]"

    def test_rfm_recency_positive(self, synthetic_ecosystem):
        tx_df, customers_df, _ = synthetic_ecosystem
        eng = StrategistEngine(tx_df, customers_df, snapshot_day=730)
        rfm = eng.compute_rfm()
        assert (rfm["recency"] >= 0).all()

    def test_rfm_frequency_positive(self, synthetic_ecosystem):
        tx_df, customers_df, _ = synthetic_ecosystem
        eng = StrategistEngine(tx_df, customers_df, snapshot_day=730)
        rfm = eng.compute_rfm()
        assert (rfm["frequency"] > 0).all()

    def test_rfm_monetary_positive(self, synthetic_ecosystem):
        tx_df, customers_df, _ = synthetic_ecosystem
        eng = StrategistEngine(tx_df, customers_df, snapshot_day=730)
        rfm = eng.compute_rfm()
        assert (rfm["monetary"] > 0).all()

    def test_rfm_label_is_string(self, synthetic_ecosystem):
        tx_df, customers_df, _ = synthetic_ecosystem
        eng = StrategistEngine(tx_df, customers_df, snapshot_day=730)
        rfm = eng.compute_rfm()
        assert rfm["rfm_label"].dtype == object

    def test_rfm_composite_in_range(self, synthetic_ecosystem):
        tx_df, customers_df, _ = synthetic_ecosystem
        eng = StrategistEngine(tx_df, customers_df, snapshot_day=730)
        rfm = eng.compute_rfm()
        assert rfm["rfm_composite"].between(1, 5).all()


# ─────────────────────────────────────────────
# Survival model tests
# ─────────────────────────────────────────────

class TestSurvivalFit:
    def test_fit_survival_adds_hazard_column(self, synthetic_ecosystem):
        tx_df, customers_df, quant_features = synthetic_ecosystem
        eng     = StrategistEngine(tx_df, customers_df, snapshot_day=730)
        rfm     = eng.compute_rfm()
        surv_df = eng.fit_survival(rfm, quant_features)
        assert "churn_hazard" in surv_df.columns

    def test_fit_survival_adds_median_survival(self, synthetic_ecosystem):
        tx_df, customers_df, quant_features = synthetic_ecosystem
        eng     = StrategistEngine(tx_df, customers_df, snapshot_day=730)
        rfm     = eng.compute_rfm()
        surv_df = eng.fit_survival(rfm, quant_features)
        assert "median_survival" in surv_df.columns

    def test_fit_survival_adds_horizon_columns(self, synthetic_ecosystem):
        tx_df, customers_df, quant_features = synthetic_ecosystem
        eng     = StrategistEngine(tx_df, customers_df, snapshot_day=730)
        rfm     = eng.compute_rfm()
        surv_df = eng.fit_survival(rfm, quant_features)
        for h in [30, 60, 90, 180]:
            assert f"survival_{h}d" in surv_df.columns

    def test_survival_probabilities_in_range(self, synthetic_ecosystem):
        tx_df, customers_df, quant_features = synthetic_ecosystem
        eng     = StrategistEngine(tx_df, customers_df, snapshot_day=730)
        rfm     = eng.compute_rfm()
        surv_df = eng.fit_survival(rfm, quant_features)
        for h in [30, 60, 90, 180]:
            col = surv_df[f"survival_{h}d"].dropna()
            assert (col >= 0).all() and (col <= 1).all(), f"survival_{h}d out of [0,1]"

    def test_churn_risk_score_in_range(self, synthetic_ecosystem):
        tx_df, customers_df, quant_features = synthetic_ecosystem
        eng     = StrategistEngine(tx_df, customers_df, snapshot_day=730)
        rfm     = eng.compute_rfm()
        surv_df = eng.fit_survival(rfm, quant_features)
        risk    = surv_df["churn_risk_score"].dropna()
        assert (risk >= 0).all() and (risk <= 1).all()

    def test_cox_concordance_above_chance(self, synthetic_ecosystem):
        tx_df, customers_df, quant_features = synthetic_ecosystem
        eng = StrategistEngine(tx_df, customers_df, snapshot_day=730)
        rfm = eng.compute_rfm()
        eng.fit_survival(rfm, quant_features)
        assert eng.cox.concordance_index_ >= 0.45  # above pure chance

    def test_revenue_at_risk_has_expected_columns(self, synthetic_ecosystem):
        tx_df, customers_df, quant_features = synthetic_ecosystem
        eng     = StrategistEngine(tx_df, customers_df, snapshot_day=730)
        rfm     = eng.compute_rfm()
        surv_df = eng.fit_survival(rfm, quant_features)
        rar_df  = StrategistEngine.revenue_at_risk_by_segment(surv_df)
        for col in ["rfm_label", "n_customers", "total_revenue_at_risk", "avg_churn_risk"]:
            assert col in rar_df.columns

    def test_revenue_at_risk_non_negative(self, synthetic_ecosystem):
        tx_df, customers_df, quant_features = synthetic_ecosystem
        eng     = StrategistEngine(tx_df, customers_df, snapshot_day=730)
        rfm     = eng.compute_rfm()
        surv_df = eng.fit_survival(rfm, quant_features)
        rar_df  = StrategistEngine.revenue_at_risk_by_segment(surv_df)
        assert (rar_df["total_revenue_at_risk"] >= 0).all()
