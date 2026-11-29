"""Synthetic prices, so the pipeline runs without a network connection.

NOT MARKET DATA. The columns reuse the portfolio tickers only so that the same
code path runs; no level, volatility or correlation is estimated from them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as cfg

LABEL = "SYNTHETIC DATA - NOT REAL MARKET PRICES"


def sample_raw_prices(seed: int = 7, start: str = cfg.START_DATE,
                      end: str = cfg.END_DATE) -> pd.DataFrame:
    """Daily prices in the layout of `data.download_prices` (end date excluded).

    One common factor with GARCH(1,1) variance and Student-t shocks gives
    correlation, volatility clustering and fat tails; each asset adds its own
    normal noise. EURUSD is an independent random walk.
    """
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end, inclusive="left")
    n, k = len(days), len(cfg.TICKERS)

    omega, a, b, nu = 2e-6, 0.08, 0.90, 6.0
    shocks = rng.standard_t(nu, n) * np.sqrt((nu - 2) / nu)     # unit variance
    factor = np.empty(n)
    var = omega / (1 - a - b)                                   # start at the long-run level
    for t in range(n):
        factor[t] = np.sqrt(var) * shocks[t]
        var = omega + a * factor[t] ** 2 + b * var

    beta = rng.uniform(0.8, 1.2, k)
    idio = rng.normal(0, 0.011, (n, k))
    returns = 0.0002 + np.outer(factor, beta) + idio
    prices = pd.DataFrame(100 * np.exp(np.cumsum(returns, axis=0)),
                          index=days, columns=list(cfg.TICKERS))
    prices[cfg.FX_TICKER] = 1.10 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    prices.index.name = "Date"
    return prices
