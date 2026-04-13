"""
tests/test_quant_engine.py
============================
Unit tests for Engine 1 — The Quant.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from engines.quant_engine import QuantEngine, _rsi, _macd, _bollinger, _atr


# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────

@pytest.fixture
def sample_tx() -> pd.DataFrame:
    """80 transactions for a single customer with enough history."""
    rng = np.random.default_rng(42)
    days = np.sort(rng.integers(1, 200, 80))
    return pd.DataFrame({
        "customer_id": ["C00001"] * 80,
        "day":         days.tolist(),
        "amount":      rng.lognormal(5, 0.8, 80).tolist(),
        "category":    rng.choice(
            ["subscription", "one_time", "premium", "refund"], 80
        ).tolist(),
    })


@pytest.fixture
def multi_customer_tx() -> pd.DataFrame:
    """3 customers with varying activity levels."""
    rng = np.random.default_rng(0)
    rows = []
    for cid_i, n_tx in enumerate([80, 60, 35]):
        cid  = f"C{cid_i:05d}"
        days = np.sort(rng.integers(1, 300, n_tx))
        for d in days:
            rows.append({
                "customer_id": cid,
                "day":         int(d),
                "amount":      float(rng.lognormal(5, 0.8)),
                "category":    rng.choice(["subscription", "one_time", "premium", "refund"]),
            })
    return pd.DataFrame(rows)


@pytest.fixture
def price_series() -> pd.Series:
    rng = np.random.default_rng(7)
    log_ret = rng.normal(0.0003, 0.01, 252)
    prices  = 100.0 * np.exp(np.cumsum(log_ret))
    return pd.Series(prices, name="close")


# ─────────────────────────────────────────────
# Primitive indicator tests
# ─────────────────────────────────────────────

class TestIndicatorPrimitives:
    def test_rsi_bounds(self, price_series):
        val = _rsi(price_series, 14)
        assert 0.0 <= val <= 100.0, f"RSI out of [0,100]: {val}"

    def test_rsi_short_series_returns_50(self):
        short = pd.Series([10.0, 12.0, 11.0])
        val   = _rsi(short, 14)
        assert val == 50.0

    def test_macd_keys(self, price_series):
        result = _macd(price_series)
        assert set(result.keys()) == {"macd", "macd_signal", "macd_hist"}

    def test_macd_hist_is_difference(self, price_series):
        result = _macd(price_series)
        expected = result["macd"] - result["macd_signal"]
        assert abs(result["macd_hist"] - expected) < 1e-9

    def test_bollinger_keys(self, price_series):
        result = _bollinger(price_series)
        assert {"bb_upper", "bb_lower", "bb_bandwidth", "bb_pct_b"}.issubset(result.keys())

    def test_bollinger_upper_gt_lower(self, price_series):
        result = _bollinger(price_series)
        assert result["bb_upper"] > result["bb_lower"]

    def test_bollinger_bandwidth_positive(self, price_series):
        result = _bollinger(price_series)
        assert result["bb_bandwidth"] >= 0.0

    def test_atr_positive(self, price_series):
        std = price_series.rolling(5).std().fillna(price_series.std())
        high  = price_series + 0.5 * std
        low   = price_series - 0.5 * std
        value = _atr(high, low, price_series, 14)
        assert value >= 0.0


# ─────────────────────────────────────────────
# QuantEngine integration tests
# ─────────────────────────────────────────────

class TestQuantEngine:
    def test_output_has_one_row_per_customer(self, sample_tx):
        engine   = QuantEngine(sample_tx)
        features = engine.compute_customer_features()
        assert len(features) == 1
        assert features.iloc[0]["customer_id"] == "C00001"

    def test_required_columns_present(self, sample_tx):
        engine   = QuantEngine(sample_tx)
        features = engine.compute_customer_features()
        required = [
            "spending_rsi",
            "spending_momentum_7d",
            "spending_momentum_30d",
            "tx_volatility_30d",
            "bb_pct_b",
            "macd",
            "macd_hist",
            "ema_cross_7_21",
            "adx",
            "active_days_ratio",
        ]
        missing = [c for c in required if c not in features.columns]
        assert missing == [], f"Missing columns: {missing}"

    def test_no_nan_in_output(self, sample_tx):
        engine   = QuantEngine(sample_tx)
        features = engine.compute_customer_features()
        nan_cols = features.columns[features.isna().any()].tolist()
        assert nan_cols == [], f"NaN found in: {nan_cols}"

    def test_no_inf_in_output(self, sample_tx):
        import numpy as np
        engine   = QuantEngine(sample_tx)
        features = engine.compute_customer_features()
        numeric  = features.select_dtypes(include=[np.number])
        assert not np.isinf(numeric.values).any(), "Inf values found in features"

    def test_rsi_column_in_bounds(self, sample_tx):
        engine   = QuantEngine(sample_tx)
        features = engine.compute_customer_features()
        rsi_val  = features["spending_rsi"].iloc[0]
        assert 0.0 <= rsi_val <= 100.0, f"spending_rsi={rsi_val} out of bounds"

    def test_active_days_ratio_in_bounds(self, sample_tx):
        engine   = QuantEngine(sample_tx)
        features = engine.compute_customer_features()
        ratio    = features["active_days_ratio"].iloc[0]
        assert 0.0 <= ratio <= 1.0, f"active_days_ratio={ratio} out of [0,1]"

    def test_multi_customer_output_shape(self, multi_customer_tx):
        engine   = QuantEngine(multi_customer_tx)
        features = engine.compute_customer_features()
        # All 3 customers have ≥30 observations
        assert len(features) == 3

    def test_sparse_customer_filtered(self):
        """Customer with fewer than MIN_OBSERVATIONS transactions is excluded."""
        rng = np.random.default_rng(99)
        sparse_tx = pd.DataFrame({
            "customer_id": ["SPARSE"] * 10,
            "day":         np.sort(rng.integers(1, 50, 10)).tolist(),
            "amount":      rng.lognormal(4, 0.5, 10).tolist(),
            "category":    ["one_time"] * 10,
        })
        engine   = QuantEngine(sparse_tx)
        features = engine.compute_customer_features()
        assert len(features) == 0, "Sparse customer should be filtered out"

    def test_feature_count_at_least_40(self, sample_tx):
        engine   = QuantEngine(sample_tx)
        features = engine.compute_customer_features()
        n_feat   = features.shape[1] - 1  # exclude customer_id
        assert n_feat >= 40, f"Expected ≥40 features, got {n_feat}"

    def test_premium_ratio_in_bounds(self, sample_tx):
        engine   = QuantEngine(sample_tx)
        features = engine.compute_customer_features()
        ratio    = features["premium_ratio"].iloc[0]
        assert 0.0 <= ratio <= 1.0

    def test_refund_ratio_in_bounds(self, sample_tx):
        engine   = QuantEngine(sample_tx)
        features = engine.compute_customer_features()
        ratio    = features["refund_ratio"].iloc[0]
        assert 0.0 <= ratio <= 1.0
