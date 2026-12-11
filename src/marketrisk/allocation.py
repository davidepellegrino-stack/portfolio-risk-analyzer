"""Equal-risk-contribution (risk-parity) weights, and what they change out of sample.

The weights solve w_i * (S w)_i = w_j * (S w)_j for all i, j, i.e. every position
contributes the same share of portfolio variance (and therefore of normal VaR, see
attribution.component_var). Spinu (2013) shows this is the minimiser of the convex
problem  0.5 * y' S y - (1/n) * sum(log y_i),  rescaled to sum to one, so Newton's
method with a step that keeps y positive converges to the unique long-only solution.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import attribution


def risk_parity_weights(cov, tol: float = 1e-12, max_iter: int = 100) -> np.ndarray:
    """Long-only weights, summing to one, with equal contributions to variance."""
    cov = np.asarray(cov, dtype=float)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError("cov must be a square matrix")
    if not np.allclose(cov, cov.T, atol=1e-12):
        raise ValueError("cov must be symmetric")
    n = cov.shape[0]
    if np.linalg.eigvalsh(cov).min() <= 0:
        raise ValueError("cov must be positive definite")
    y = np.full(n, 1 / np.sqrt(np.trace(cov)))            # any positive start works
    for _ in range(max_iter):
        grad = cov @ y - 1 / (n * y)
        if np.abs(grad).max() < tol * max(1.0, np.abs(cov @ y).max()):
            break
        hess = cov + np.diag(1 / (n * y**2))
        step = np.linalg.solve(hess, grad)
        t = 1.0
        while np.any(y - t * step <= 0):                  # stay inside y > 0
            t /= 2
        y = y - t * step
    return y / y.sum()


def compare_allocations(asset_returns: pd.DataFrame, n_est: int, equal_weights: np.ndarray,
                        alpha: float = 0.01) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Equal weight against risk parity, with the weights set on the first n_est days only.

    Returns (per-asset table, per-portfolio table). Shares of risk are shares of
    variance (= shares of normal VaR) computed on the estimation sample and on the
    out-of-sample days; the portfolio table reports realised daily volatility,
    normal 99% VaR from the out-of-sample covariance and historical 99% VaR.
    Weights are held fixed (rebalanced daily), as everywhere else in this repository.
    """
    est, oos = asset_returns.iloc[:n_est], asset_returns.iloc[n_est:]
    erc = risk_parity_weights(est.cov().to_numpy())
    book = {"Equal weight": np.asarray(equal_weights, dtype=float), "Risk parity": erc}

    assets = pd.DataFrame(index=asset_returns.columns)
    for name, w in book.items():
        assets[f"weight_% ({name})"] = 100 * w
        for label, sample in (("estimation", est), ("out of sample", oos)):
            comp = attribution.component_var(sample, w, alpha)
            assets[f"share_of_var_% ({name}, {label})"] = comp["share_of_var_%"]

    rows = {}
    z = -stats.norm.ppf(alpha)
    for name, w in book.items():
        port = oos @ w
        sigma_normal = float(np.sqrt(w @ oos.cov().to_numpy() @ w))
        rows[name] = {"daily_vol_%": 100 * port.std(),
                      "normal_var_%": 100 * z * sigma_normal,
                      "historical_var_%": -100 * port.quantile(alpha),
                      "worst_day_%": 100 * port.min(),
                      "largest_weight_%": 100 * w.max(),
                      "largest_share_of_var_%": assets[f"share_of_var_% ({name}, out of sample)"].max()}
    return assets, pd.DataFrame(rows).T
