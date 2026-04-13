"""
tests/test_brain_engine.py
============================
Unit tests for Engine 3 — The Brain (XGBoost + SHAP + Retention).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from engines.brain_engine import BrainEngine, compute_ltv, _optimise_threshold, STRATEGY_PLAYBOOKS
from utils.metrics import revenue_at_risk


# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────

@pytest.fixture
def merged_df() -> pd.DataFrame:
    """Synthetic merged DataFrame that BrainEngine.prepare_features expects."""
    rng = np.random.default_rng(42)
    N   = 400

    df = pd.DataFrame({
        "customer_id":           [f"C{i:05d}" for i in range(N)],
        "rfm_label":             rng.choice(
            ["Champion", "Loyal", "At Risk", "Needs Attention",
             "Lost", "Hibernating", "Promising"], N
        ),
        "churned":               rng.integers(0, 2, N),
        # RFM
        "recency":               rng.integers(1, 365, N).astype(float),
        "frequency":             rng.integers(1, 100, N).astype(float),
        "monetary":              rng.uniform(50, 5000, N),
        "rfm_composite":         rng.uniform(1, 5, N),
        "avg_order_value":       rng.uniform(20, 500, N),
        # Quant
        "spending_momentum_7d":  rng.normal(0, 10, N),
        "spending_momentum_30d": rng.normal(0, 25, N),
        "tx_volatility_30d":     rng.uniform(0.1, 50, N),
        "tx_volatility_ratio":   rng.uniform(0.1, 5, N),
        "spending_rsi":          rng.uniform(10, 90, N),
        "macd":                  rng.normal(0, 2, N),
        "macd_hist":             rng.normal(0, 1, N),
        "bb_pct_b":              rng.uniform(-0.5, 1.5, N),
        "bb_bandwidth":          rng.uniform(0.01, 0.5, N),
        "total_spend_30d":       rng.uniform(100, 10000, N),
        "total_spend_90d":       rng.uniform(300, 30000, N),
        "spend_acceleration":    rng.normal(0, 5, N),
        "active_days_ratio":     rng.uniform(0.1, 1.0, N),
        "avg_tx_amount":         rng.uniform(20, 300, N),
        "tx_count_30d":          rng.integers(0, 30, N).astype(float),
        "amount_cv":             rng.uniform(0.1, 2.0, N),
        "premium_ratio":         rng.uniform(0, 0.5, N),
        "refund_ratio":          rng.uniform(0, 0.1, N),
        # Survival
        "churn_hazard":          rng.uniform(0.01, 5.0, N),
        "churn_risk_score":      rng.uniform(0, 1, N),
        "survival_90d":          rng.uniform(0, 1, N),
        "median_survival":       rng.uniform(30, 500, N),
    })
    return df


@pytest.fixture
def trained_brain(merged_df) -> tuple:
    brain        = BrainEngine()
    X, y, cols   = brain.prepare_features(merged_df)
    metrics      = brain.train(X, y)
    return brain, X, y, metrics


# ─────────────────────────────────────────────
# Threshold optimisation
# ─────────────────────────────────────────────

class TestThresholdOptimisation:
    def test_returns_valid_threshold(self):
        rng    = np.random.default_rng(1)
        y_true = rng.integers(0, 2, 200)
        y_prob = rng.uniform(0, 1, 200)
        t, fb  = _optimise_threshold(y_true, y_prob, beta=2.0)
        assert 0.10 <= t <= 0.80
        assert 0.0  <= fb <= 1.0

    def test_perfect_prob_gives_high_fbeta(self):
        y_true = np.array([0, 0, 0, 1, 1, 1, 1, 1])
        y_prob = np.array([0.1, 0.1, 0.1, 0.9, 0.9, 0.8, 0.85, 0.95])
        _, fb  = _optimise_threshold(y_true, y_prob, beta=2.0)
        assert fb > 0.8


# ─────────────────────────────────────────────
# BrainEngine.prepare_features
# ─────────────────────────────────────────────

class TestPrepareFeatures:
    def test_returns_no_nan(self, merged_df):
        brain    = BrainEngine()
        X, y, _  = brain.prepare_features(merged_df)
        assert not X.isna().any().any()

    def test_y_is_binary(self, merged_df):
        brain   = BrainEngine()
        _, y, _ = brain.prepare_features(merged_df)
        assert set(y.unique()).issubset({0, 1})

    def test_x_has_multiple_features(self, merged_df):
        brain    = BrainEngine()
        X, _, _  = brain.prepare_features(merged_df)
        assert X.shape[1] >= 10


# ─────────────────────────────────────────────
# BrainEngine.train
# ─────────────────────────────────────────────

class TestBrainTrain:
    def test_metrics_keys(self, trained_brain):
        _, _, _, metrics = trained_brain
        assert "oof_auc"    in metrics
        assert "oof_fbeta2" in metrics
        assert "threshold"  in metrics

    def test_auc_above_chance(self, trained_brain):
        _, _, _, metrics = trained_brain
        assert metrics["oof_auc"] >= 0.45, f"AUC too low: {metrics['oof_auc']}"

    def test_threshold_in_valid_range(self, trained_brain):
        _, _, _, metrics = trained_brain
        assert 0.05 <= metrics["threshold"] <= 0.95

    def test_feature_importance_populated(self, trained_brain):
        brain, _, _, _ = trained_brain
        assert len(brain.feature_importance_df) > 0
        assert "feature" in brain.feature_importance_df.columns

    def test_explainer_is_set(self, trained_brain):
        brain, _, _, _ = trained_brain
        assert brain.explainer is not None


# ─────────────────────────────────────────────
# BrainEngine.predict_with_shap
# ─────────────────────────────────────────────

class TestPredictWithShap:
    def test_output_has_expected_columns(self, trained_brain, merged_df):
        brain, X, _, _ = trained_brain
        result          = brain.predict_with_shap(X)
        assert "churn_prob"       in result.columns
        assert "top_shap_drivers" in result.columns

    def test_churn_probs_in_range(self, trained_brain, merged_df):
        brain, X, _, _ = trained_brain
        result          = brain.predict_with_shap(X)
        assert (result["churn_prob"] >= 0).all()
        assert (result["churn_prob"] <= 1).all()

    def test_output_length_matches_input(self, trained_brain, merged_df):
        brain, X, _, _ = trained_brain
        result          = brain.predict_with_shap(X)
        assert len(result) == len(X)

    def test_shap_drivers_is_string(self, trained_brain, merged_df):
        brain, X, _, _ = trained_brain
        result          = brain.predict_with_shap(X)
        assert result["top_shap_drivers"].dtype == object


# ─────────────────────────────────────────────
# Retention strategy
# ─────────────────────────────────────────────

class TestRetentionStrategy:
    @pytest.mark.parametrize("segment", list(STRATEGY_PLAYBOOKS.keys()))
    def test_all_segments_produce_strategy(self, trained_brain, segment):
        brain, _, _, _ = trained_brain
        plan = brain.retention_strategy(
            segment=segment, churn_prob=0.6, ltv=500.0,
            shap_drivers="spending_rsi: +0.3 | tx_volatility_30d: +0.2"
        )
        assert "urgency"          in plan
        assert "retention_budget" in plan
        assert "action"           in plan
        assert plan["retention_budget"] >= 0

    def test_high_churn_prob_gives_high_urgency(self, trained_brain):
        brain, _, _, _ = trained_brain
        plan = brain.retention_strategy(
            segment="At Risk", churn_prob=0.90, ltv=800.0, shap_drivers=""
        )
        assert plan["urgency"] == "HIGH"

    def test_low_churn_prob_gives_low_urgency(self, trained_brain):
        brain, _, _, _ = trained_brain
        plan = brain.retention_strategy(
            segment="Champion", churn_prob=0.05, ltv=2000.0, shap_drivers=""
        )
        assert plan["urgency"] == "LOW"

    def test_budget_is_ltv_fraction(self, trained_brain):
        brain, _, _, _ = trained_brain
        ltv  = 1000.0
        plan = brain.retention_strategy(
            segment="Champion", churn_prob=0.05, ltv=ltv, shap_drivers=""
        )
        assert plan["retention_budget"] <= ltv * 0.40  # sanity cap


# ─────────────────────────────────────────────
# LTV calculator
# ─────────────────────────────────────────────

class TestComputeLTV:
    def test_ltv_non_negative(self):
        rng = np.random.default_rng(5)
        N   = 100
        tx  = pd.DataFrame({
            "customer_id": [f"C{i:05d}" for i in range(N)] * 10,
            "day":         rng.integers(1, 365, N * 10).tolist(),
            "amount":      rng.lognormal(4, 0.8, N * 10).tolist(),
        })
        cust = pd.DataFrame({
            "customer_id": [f"C{i:05d}" for i in range(N)],
            "churn_prob":  rng.uniform(0.05, 0.90, N),
        })
        churn_series = pd.Series(
            rng.uniform(0.05, 0.90, N),
            index=[f"C{i:05d}" for i in range(N)],
        )
        ltv_df = compute_ltv(tx, cust, churn_series)
        assert (ltv_df["ltv"] >= 0).all()

    def test_ltv_output_has_customer_id(self):
        rng  = np.random.default_rng(6)
        N    = 20
        tx   = pd.DataFrame({
            "customer_id": [f"C{i:05d}" for i in range(N)] * 5,
            "day":         rng.integers(1, 200, N * 5).tolist(),
            "amount":      rng.lognormal(4, 0.5, N * 5).tolist(),
        })
        cust = pd.DataFrame({
            "customer_id": [f"C{i:05d}" for i in range(N)],
            "churn_prob":  rng.uniform(0.05, 0.80, N),
        })
        churn_series = pd.Series(
            rng.uniform(0.05, 0.80, N),
            index=[f"C{i:05d}" for i in range(N)],
        )
        ltv_df = compute_ltv(tx, cust, churn_series)
        assert "customer_id" in ltv_df.columns
        assert "ltv"         in ltv_df.columns


# ─────────────────────────────────────────────
# Revenue at risk utility
# ─────────────────────────────────────────────

class TestRevenueAtRisk:
    def test_rar_has_required_columns(self, merged_df):
        merged_df["churn_prob"] = 0.5
        merged_df["ltv"]        = 500.0
        rar = revenue_at_risk(merged_df, beta=2.0)
        for col in ["segment", "n_customers", "fbeta2_score",
                    "revenue_at_risk", "total_ltv"]:
            assert col in rar.columns

    def test_rar_non_negative(self, merged_df):
        merged_df["churn_prob"] = np.random.default_rng(3).uniform(0, 1, len(merged_df))
        merged_df["ltv"]        = np.random.default_rng(3).uniform(100, 2000, len(merged_df))
        rar = revenue_at_risk(merged_df, beta=2.0)
        assert (rar["revenue_at_risk"] >= 0).all()

    def test_rar_sorted_descending(self, merged_df):
        merged_df["churn_prob"] = np.random.default_rng(4).uniform(0, 1, len(merged_df))
        merged_df["ltv"]        = np.random.default_rng(4).uniform(100, 2000, len(merged_df))
        rar = revenue_at_risk(merged_df, beta=2.0)
        vals = rar["revenue_at_risk"].tolist()
        assert vals == sorted(vals, reverse=True)
