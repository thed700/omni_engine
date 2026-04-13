"""
src/engines/quant_engine.py
============================
Engine 1 — The Quant
---------------------
Applies 40+ institutional-grade technical indicators to customer transaction
time series. Treats daily customer spend as a price proxy:

  Close  → 7d rolling avg spend
  Volume → daily transaction count
  High   → rolling max spend
  Low    → rolling min spend

Produces features like 'Spending Momentum', 'Transaction Volatility',
'RSI-of-Spend', 'MACD', 'Bollinger Position', 'ADX Trend Strength', etc.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import List


# ─────────────────────────────────────────────────────────────────
# Indicator primitives (stateless, operate on pd.Series)
# ─────────────────────────────────────────────────────────────────

def _sma(s: pd.Series, w: int) -> pd.Series:
    return s.rolling(w, min_periods=1).mean()

def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()

def _std(s: pd.Series, w: int) -> pd.Series:
    return s.rolling(w, min_periods=2).std().fillna(0)

def _rsi(s: pd.Series, period: int = 14) -> float:
    delta = s.diff().dropna()
    if len(delta) < period:
        return 50.0
    gain = delta.clip(lower=0).rolling(period, min_periods=1).mean()
    loss = (-delta.clip(upper=0)).rolling(period, min_periods=1).mean()
    rs = gain / (loss + 1e-9)
    rsi_series = 100 - (100 / (1 + rs))
    return float(rsi_series.iloc[-1])

def _macd(s: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> dict:
    ema_fast = _ema(s, min(fast, len(s)))
    ema_slow = _ema(s, min(slow, len(s)))
    line = ema_fast - ema_slow
    sig  = _ema(line, min(signal, len(s)))
    hist = line - sig
    return {
        "macd":        float(line.iloc[-1]),
        "macd_signal": float(sig.iloc[-1]),
        "macd_hist":   float(hist.iloc[-1]),
    }

def _bollinger(s: pd.Series, window: int = 20) -> dict:
    w   = min(window, len(s))
    ma  = _sma(s, w)
    std = _std(s, w)
    upper = ma + 2 * std
    lower = ma - 2 * std
    last  = float(s.iloc[-1])
    bw    = float((upper - lower).iloc[-1] / (ma.iloc[-1] + 1e-9))
    pct_b = float((last - lower.iloc[-1]) / (upper.iloc[-1] - lower.iloc[-1] + 1e-9))
    return {
        "bb_upper":     float(upper.iloc[-1]),
        "bb_lower":     float(lower.iloc[-1]),
        "bb_bandwidth": bw,
        "bb_pct_b":     np.clip(pct_b, -1, 2),
    }

def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float:
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs(),
    ], axis=1).max(axis=1)
    return float(tr.ewm(alpha=1/max(period, 2), adjust=False).mean().iloc[-1])

def _stochastic(high: pd.Series, low: pd.Series, close: pd.Series,
                period: int = 14) -> dict:
    p = min(period, len(close))
    lo = low.rolling(p, min_periods=1).min()
    hi = high.rolling(p, min_periods=1).max()
    k  = 100 * (close - lo) / (hi - lo + 1e-9)
    d  = k.rolling(3, min_periods=1).mean()
    return {"stoch_k": float(k.iloc[-1]), "stoch_d": float(d.iloc[-1])}

def _cci(high: pd.Series, low: pd.Series, close: pd.Series,
         period: int = 20) -> float:
    p  = min(period, len(close))
    tp = (high + low + close) / 3
    ma = tp.rolling(p, min_periods=1).mean()
    md = tp.rolling(p, min_periods=1).apply(
        lambda x: np.mean(np.abs(x - x.mean())), raw=True
    )
    return float(((tp - ma) / (0.015 * md + 1e-9)).iloc[-1])

def _williams_r(high: pd.Series, low: pd.Series, close: pd.Series,
                period: int = 14) -> float:
    p  = min(period, len(close))
    hi = high.rolling(p, min_periods=1).max()
    lo = low.rolling(p, min_periods=1).min()
    return float((-100 * (hi - close) / (hi - lo + 1e-9)).iloc[-1])

def _roc(s: pd.Series, period: int = 10) -> float:
    if len(s) <= period:
        return 0.0
    return float(s.pct_change(period).iloc[-1] * 100)

def _momentum(s: pd.Series, period: int = 10) -> float:
    if len(s) <= period:
        return 0.0
    return float(s.iloc[-1] - s.iloc[-1 - period])

def _adx(high: pd.Series, low: pd.Series, close: pd.Series,
         period: int = 14) -> dict:
    period = min(period, max(len(close) - 1, 2))
    up     = high.diff()
    down   = -low.diff()
    plus_dm  = np.where((up > down) & (up > 0),   up,   0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)

    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs(),
    ], axis=1).max(axis=1)

    atr_s     = tr.ewm(alpha=1/period, adjust=False).mean()
    plus_di   = 100 * pd.Series(plus_dm,  index=high.index).ewm(alpha=1/period, adjust=False).mean() / (atr_s + 1e-9)
    minus_di  = 100 * pd.Series(minus_dm, index=high.index).ewm(alpha=1/period, adjust=False).mean() / (atr_s + 1e-9)
    dx        = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-9)
    adx_val   = dx.ewm(alpha=1/period, adjust=False).mean()

    return {
        "adx":       float(adx_val.iloc[-1]),
        "plus_di":   float(plus_di.iloc[-1]),
        "minus_di":  float(minus_di.iloc[-1]),
    }

def _dema(s: pd.Series, period: int = 20) -> float:
    p    = min(period, len(s))
    ema1 = _ema(s, p)
    ema2 = _ema(ema1, p)
    return float((2 * ema1 - ema2).iloc[-1])

def _tema(s: pd.Series, period: int = 20) -> float:
    p    = min(period, len(s))
    ema1 = _ema(s, p)
    ema2 = _ema(ema1, p)
    ema3 = _ema(ema2, p)
    return float((3 * ema1 - 3 * ema2 + ema3).iloc[-1])

def _trix(s: pd.Series, period: int = 15) -> float:
    p    = min(period, len(s))
    ema1 = _ema(s, p)
    ema2 = _ema(ema1, p)
    ema3 = _ema(ema2, p)
    return float(ema3.pct_change().iloc[-1] * 100)

def _vwap_proxy(close: pd.Series, volume: pd.Series, window: int = 20) -> float:
    w = min(window, len(close))
    numer = (close * volume).rolling(w, min_periods=1).sum()
    denom = volume.rolling(w, min_periods=1).sum()
    return float((numer / (denom + 1e-9)).iloc[-1])

def _obv(close: pd.Series, volume: pd.Series) -> float:
    sign = np.sign(close.diff().fillna(0))
    return float((sign * volume).cumsum().iloc[-1])

def _z_score(s: pd.Series, window: int = 20) -> float:
    w  = min(window, len(s))
    mu = s.rolling(w, min_periods=2).mean().iloc[-1]
    sd = s.rolling(w, min_periods=2).std().iloc[-1]
    return float((s.iloc[-1] - mu) / (sd + 1e-9))

def _max_drawdown(s: pd.Series) -> float:
    cummax = s.cummax()
    dd = (s - cummax) / (cummax + 1e-9)
    return float(dd.min())

def _sharpe_proxy(s: pd.Series, window: int = 30) -> float:
    w      = min(window, len(s))
    ret    = s.pct_change().dropna()
    if len(ret) < 2:
        return 0.0
    mu_r   = ret.iloc[-w:].mean()
    std_r  = ret.iloc[-w:].std()
    return float(mu_r / (std_r + 1e-9) * np.sqrt(252))


# ─────────────────────────────────────────────────────────────────
# Main Engine
# ─────────────────────────────────────────────────────────────────

class QuantEngine:
    """
    Computes 40+ quant-style features from customer transaction trends.
    Input: raw transactions DataFrame with columns [customer_id, day, amount, category]
    Output: per-customer feature DataFrame
    """

    MIN_OBSERVATIONS = 30   # skip customers with fewer data points

    def __init__(self, tx_df: pd.DataFrame):
        self.tx = tx_df.copy()

    def _build_daily_series(self, grp: pd.DataFrame) -> pd.Series:
        daily = grp.groupby("day")["amount"].sum()
        full_range = range(int(daily.index.min()), int(daily.index.max()) + 1)
        return daily.reindex(full_range, fill_value=0.0)

    def compute_customer_features(self) -> pd.DataFrame:
        records: List[dict] = []

        for cid, grp in self.tx.groupby("customer_id"):
            if len(grp) < self.MIN_OBSERVATIONS:
                continue

            s = self._build_daily_series(grp)

            # Derived OHLC proxies from daily spend
            close  = s
            volume = grp.groupby("day")["amount"].count().reindex(s.index, fill_value=0).astype(float)
            high   = s.rolling(5, min_periods=1).max()
            low    = s.rolling(5, min_periods=1).min()

            macd_vals = _macd(s)
            bb_vals   = _bollinger(s)
            stoch     = _stochastic(high, low, close)
            adx_vals  = _adx(high, low, close)

            feat: dict = {"customer_id": cid}

            # ── Trend / Momentum (10 features) ──────────────────────
            feat["spending_momentum_7d"]   = s.iloc[-7:].mean()  - s.iloc[-14:-7].mean()
            feat["spending_momentum_14d"]  = s.iloc[-14:].mean() - s.iloc[-28:-14].mean()
            feat["spending_momentum_30d"]  = s.iloc[-30:].mean() - s.iloc[-60:-30].mean()
            feat["ema_7"]                  = float(_ema(s, 7).iloc[-1])
            feat["ema_21"]                 = float(_ema(s, 21).iloc[-1])
            feat["ema_50"]                 = float(_ema(s, min(50, len(s))).iloc[-1])
            feat["ema_cross_7_21"]         = feat["ema_7"] - feat["ema_21"]
            feat["sma_30"]                 = float(_sma(s, 30).iloc[-1])
            feat["roc_10"]                 = _roc(s, 10)
            feat["roc_30"]                 = _roc(s, 30)

            # ── Volatility (6 features) ──────────────────────────────
            feat["tx_volatility_7d"]       = float(s.iloc[-7:].std())
            feat["tx_volatility_30d"]      = float(s.iloc[-30:].std())
            feat["tx_volatility_ratio"]    = feat["tx_volatility_30d"] / (float(s.iloc[-90:-30].std()) + 1e-9)
            feat["atr_14"]                 = _atr(high, low, close, 14)
            feat["max_drawdown"]           = _max_drawdown(s)
            feat["sharpe_proxy_30d"]       = _sharpe_proxy(s, 30)

            # ── Oscillators (8 features) ─────────────────────────────
            feat["spending_rsi"]           = _rsi(s)
            feat["stoch_k"]                = stoch["stoch_k"]
            feat["stoch_d"]                = stoch["stoch_d"]
            feat["cci_20"]                 = _cci(high, low, close, 20)
            feat["williams_r"]             = _williams_r(high, low, close)
            feat["momentum_10"]            = _momentum(s, 10)
            feat["momentum_30"]            = _momentum(s, 30)
            feat["trix_15"]                = _trix(s, 15)

            # ── MACD (3 features) ────────────────────────────────────
            feat.update(macd_vals)

            # ── Bollinger Bands (4 features) ─────────────────────────
            feat.update(bb_vals)

            # ── ADX Trend Strength (3 features) ─────────────────────
            feat.update(adx_vals)

            # ── Volume / Activity equivalents (7 features) ──────────
            feat["total_spend_30d"]        = float(s.iloc[-30:].sum())
            feat["total_spend_90d"]        = float(s.iloc[-90:].sum())
            feat["spend_acceleration"]     = (s.iloc[-7:].sum() / 7) - (s.iloc[-30:-7].sum() / 23)
            feat["active_days_ratio"]      = float((s.iloc[-30:] > 0).mean())
            feat["obv"]                    = _obv(close, volume)
            feat["vwap_20"]                = _vwap_proxy(close, volume, 20)
            feat["z_score_20"]             = _z_score(s, 20)

            # ── DEMA / TEMA (2 features) ─────────────────────────────
            feat["dema_20"]                = _dema(s, 20)
            feat["tema_20"]                = _tema(s, 20)

            # ── Customer-level behavioural (7 features) ──────────────
            feat["avg_tx_amount"]          = float(grp["amount"].mean())
            feat["tx_count_30d"]           = int(len(grp[grp["day"] >= grp["day"].max() - 30]))
            feat["tx_count_total"]         = int(len(grp))
            feat["amount_cv"]              = float(grp["amount"].std() / (grp["amount"].mean() + 1e-9))
            feat["premium_ratio"]          = float((grp["category"] == "premium").mean())
            feat["refund_ratio"]           = float((grp["category"] == "refund").mean())
            feat["subscription_ratio"]     = float((grp["category"] == "subscription").mean())

            records.append(feat)

        df = pd.DataFrame(records)
        # Replace inf / -inf with NaN, then fill NaN with 0
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.fillna(0, inplace=True)
        return df
