"""
src/data/market_generator.py
==============================
Geometric Brownian Motion synthetic market data generator.
Produces OHLCV-style data for multiple assets with Cholesky-correlated shocks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List


@dataclass
class GBMConfig:
    mu: float = 0.15
    sigma: float = 0.30
    S0: float = 100.0
    dt: float = 1 / 252


class MarketDataGenerator:
    """Generates correlated multi-asset GBM price series with OHLCV structure."""

    def __init__(self, cfg: GBMConfig, assets: List[str], seed: int = 42):
        self.cfg = cfg
        self.assets = assets
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    def _build_correlation_matrix(self) -> np.ndarray:
        n = len(self.assets)
        A = self._rng.uniform(0.2, 0.7, (n, n))
        corr = A @ A.T
        np.fill_diagonal(corr, 1.0)
        D = np.diag(1.0 / np.sqrt(np.diag(corr)))
        corr = D @ corr @ D
        # Ensure positive semi-definite
        eigvals = np.linalg.eigvalsh(corr)
        if eigvals.min() < 0:
            corr += (-eigvals.min() + 1e-8) * np.eye(n)
        return corr

    def _generate_correlated_returns(self, n_steps: int) -> np.ndarray:
        corr = self._build_correlation_matrix()
        L = np.linalg.cholesky(corr)
        Z = self._rng.standard_normal((n_steps, len(self.assets)))
        return Z @ L.T

    def generate(self, n_steps: int = 504) -> pd.DataFrame:
        """
        Returns long-format DataFrame with columns:
        date, asset, open, high, low, close, volume, log_return
        """
        cfg = self.cfg
        Z = self._generate_correlated_returns(n_steps)
        drift = (cfg.mu - 0.5 * cfg.sigma ** 2) * cfg.dt
        diffusion = cfg.sigma * np.sqrt(cfg.dt)

        dates = pd.bdate_range("2022-01-03", periods=n_steps)
        records = []

        for i, asset in enumerate(self.assets):
            log_returns = drift + diffusion * Z[:, i]
            prices = cfg.S0 * np.exp(np.cumsum(log_returns))
            noise = np.abs(self._rng.normal(0, 0.005, n_steps))

            df = pd.DataFrame({
                "date": dates,
                "asset": asset,
                "open": prices * (1 - noise / 2),
                "high": prices * (1 + noise),
                "low": prices * (1 - noise),
                "close": prices,
                "volume": self._rng.lognormal(15, 1.5, n_steps).astype(int),
                "log_return": log_returns,
            })
            records.append(df)

        result = pd.concat(records, ignore_index=True)
        result[["open", "high", "low", "close"]] = result[
            ["open", "high", "low", "close"]
        ].round(4)
        return result

    def pivot_close(self, market_df: pd.DataFrame) -> pd.DataFrame:
        """Return wide-format close prices: index=date, columns=assets."""
        return market_df.pivot(index="date", columns="asset", values="close")
