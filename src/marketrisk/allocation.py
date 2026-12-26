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
from scipy import optimize, stats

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


def tail_risk_parity_weights(asset_returns, alpha: float = 0.025, tol: float = 1e-10,
                             max_iter: int = 100) -> np.ndarray:
    """Long-only weights with equal contributions to historical ES (tail risk parity).

    Expected shortfall is convex and homogeneous of degree 1, so the same argument
    as for variance applies: minimise ES(y) - (1/n) * sum(log y_i) and rescale.
    ES is written as in Rockafellar and Uryasev (2000),
        ES(y) = min_t  t + mean(max(-r'y - t, 0)) / alpha.
    With a finite sample that function has kinks, so max(x, 0) is replaced by
    h * log(1 + exp(x / h)), and h is shrunk in steps (damped Newton for each h).
    Contributions are therefore equal up to the granularity of the tail days.
    """
    r = np.asarray(asset_returns, dtype=float)
    if r.ndim != 2 or not np.isfinite(r).all():
        raise ValueError("asset_returns must be a finite (days x assets) array")
    m, n = r.shape
    if not 0 < alpha < 1 or m * alpha < n:
        raise ValueError("need 0 < alpha < 1 and at least one tail day per asset")
    scale = r.std()                                   # work in units of daily volatility
    x = np.column_stack([-r / scale, -np.ones(m)])    # loss minus t, linear in z = (y, t)

    def value(z, h):
        if np.any(z[:n] <= 0):
            return np.inf
        return z[n] + h * np.logaddexp(0.0, x @ z / h).sum() / (alpha * m) - np.log(z[:n]).mean()

    z = np.append(np.full(n, 0.5), 1.0)
    for h in (0.3, 0.1, 0.03, 0.01, 0.003):
        for _ in range(max_iter):
            p = 0.5 * (1 + np.tanh(x @ z / (2 * h)))  # smoothed tail indicator
            grad = x.T @ p / (alpha * m)
            grad[n] += 1
            grad[:n] -= 1 / (n * z[:n])
            hess = (x.T * (p * (1 - p))) @ x / (alpha * m * h)
            hess[np.diag_indices(n)] += 1 / (n * z[:n] ** 2)
            hess[n, n] += 1e-10                       # t is unidentified if no day is near it
            step = np.linalg.solve(hess, grad)
            decrease = grad @ step
            if decrease < tol:
                break
            t, f0 = 1.0, value(z, h)
            while value(z - t * step, h) > f0 - 0.25 * t * decrease:
                t /= 2
                if t < 1e-12:
                    raise RuntimeError("tail risk parity: line search failed")
            z = z - t * step
        else:
            raise RuntimeError("tail risk parity did not converge")
    return z[:n] / z[:n].sum()


def compare_tail_parity(asset_returns: pd.DataFrame, n_est: int, equal_weights: np.ndarray,
                        es_alpha: float = 0.025, var_alpha: float = 0.01) -> pd.DataFrame:
    """Equal weight, variance parity and ES parity, weights set on the first n_est days.

    One column per portfolio: weights, the largest and smallest share of historical
    ES on the estimation and out-of-sample days, and realised out-of-sample risk.
    """
    est, oos = asset_returns.iloc[:n_est], asset_returns.iloc[n_est:]
    book = {"Equal weight": np.asarray(equal_weights, dtype=float),
            "Risk parity (variance)": risk_parity_weights(est.cov().to_numpy()),
            "Risk parity (ES)": tail_risk_parity_weights(est, es_alpha)}
    out = {}
    for name, w in book.items():
        col = {f"weight_% {asset}": 100 * x for asset, x in zip(asset_returns.columns, w)}
        for label, sample in (("estimation", est), ("out of sample", oos)):
            share = attribution.component_es(sample, w, es_alpha)["share_of_es_%"]
            col[f"largest_share_of_es_% ({label})"] = share.max()
            col[f"smallest_share_of_es_% ({label})"] = share.min()
        port = oos @ w
        col["daily_vol_%"] = 100 * port.std()
        col["historical_var_%"] = -100 * port.quantile(var_alpha)
        col["historical_es_%"] = -100 * port[port <= port.quantile(es_alpha)].mean()
        col["worst_day_%"] = 100 * port.min()
        out[name] = col
    return pd.DataFrame(out)


def resample_days(rng: np.random.Generator, m: int, block: int = 1) -> np.ndarray:
    """Row indices of one bootstrap sample of m days.

    block = 1 draws days independently (iid). block > 1 is the circular block bootstrap:
    runs of `block` consecutive days are drawn from random starting days (wrapping around
    the end of the sample), which keeps volatility clustering inside each run.
    """
    if block <= 1:
        return rng.integers(0, m, size=m)
    starts = rng.integers(0, m, size=-(-m // block))
    return ((starts[:, None] + np.arange(block)) % m).ravel()[:m]


def bootstrap_parity_weights(est_returns: pd.DataFrame, es_alpha: float = 0.025,
                             n_boot: int = 200, seed: int = 0, block: int = 1) -> pd.DataFrame:
    """How noisy are variance-parity and ES-parity weights? Resample the estimation days.

    Days are drawn with replacement and both sets of weights are refitted on each draw.
    With block = 1 the draws are iid and volatility clustering is ignored; with a longer
    block the circular block bootstrap keeps it (see `resample_days`). Per asset: the
    weight on the original sample, the bootstrap standard deviation and the 5%-95% range,
    in % of the portfolio.
    """
    est_returns = est_returns.dropna()
    m, n = est_returns.shape
    base_v = risk_parity_weights(est_returns.cov().to_numpy())
    base_e = tail_risk_parity_weights(est_returns, es_alpha)
    rng = np.random.default_rng(seed)
    draws_v, draws_e = np.empty((n_boot, n)), np.empty((n_boot, n))
    values = est_returns.to_numpy()
    for b in range(n_boot):
        sample = values[resample_days(rng, m, block)]
        draws_v[b] = risk_parity_weights(np.cov(sample.T))
        draws_e[b] = tail_risk_parity_weights(sample, es_alpha)
    out = {}
    for label, base, draws in (("variance parity", base_v, draws_v), ("ES parity", base_e, draws_e)):
        out[f"{label}: weight_%"] = 100 * base
        out[f"{label}: sd_%"] = 100 * draws.std(axis=0, ddof=1)
        out[f"{label}: p5_%"] = 100 * np.percentile(draws, 5, axis=0)
        out[f"{label}: p95_%"] = 100 * np.percentile(draws, 95, axis=0)
    return pd.DataFrame(out, index=est_returns.columns)


def _historical_es(x: np.ndarray, alpha: float) -> float:
    """Historical ES in % of a return series: minus the mean of the days at or below the alpha quantile."""
    return -100 * x[x <= np.quantile(x, alpha)].mean()


def bootstrap_oos_es(asset_returns: pd.DataFrame, n_est: int, equal_weights: np.ndarray,
                     es_alpha: float = 0.025, n_boot: int = 1000, block: int = 20,
                     seed: int = 0) -> pd.DataFrame:
    """Is the out-of-sample ES of the three allocations really different? Paired block bootstrap.

    Weights are fitted once on the first n_est days. The remaining days are resampled in
    blocks (the same days for every portfolio, so differences are paired) and the
    historical ES is recomputed on each draw. One row per portfolio (ES, bootstrap
    5%-95% range) and per difference (point estimate, range, share of draws below zero).
    The weights themselves are not refitted, so only out-of-sample sampling noise shows.
    """
    est, oos = asset_returns.iloc[:n_est], asset_returns.iloc[n_est:].dropna()
    book = {"Equal weight": np.asarray(equal_weights, dtype=float),
            "Risk parity (variance)": risk_parity_weights(est.cov().to_numpy()),
            "Risk parity (ES)": tail_risk_parity_weights(est, es_alpha)}
    port = {name: oos.to_numpy() @ w for name, w in book.items()}
    rng = np.random.default_rng(seed)
    m = len(oos)
    draws = {name: np.empty(n_boot) for name in book}
    for b in range(n_boot):
        idx = resample_days(rng, m, block)
        for name, x in port.items():
            draws[name][b] = _historical_es(x[idx], es_alpha)
    rows = {}
    for name, x in port.items():
        rows[name] = {"historical_es_%": _historical_es(x, es_alpha),
                      "p5_%": np.percentile(draws[name], 5), "p95_%": np.percentile(draws[name], 95),
                      "share_of_draws_below_zero": np.nan}
    for a, c in (("Risk parity (variance)", "Equal weight"),
                 ("Risk parity (ES)", "Risk parity (variance)"),
                 ("Risk parity (ES)", "Equal weight")):
        d = draws[a] - draws[c]
        rows[f"{a} minus {c}"] = {
            "historical_es_%": _historical_es(port[a], es_alpha) - _historical_es(port[c], es_alpha),
            "p5_%": np.percentile(d, 5), "p95_%": np.percentile(d, 95),
            "share_of_draws_below_zero": float((d < 0).mean())}
    return pd.DataFrame(rows).T


def min_variance_weights(cov) -> np.ndarray:
    """Long-only, fully invested weights with the smallest variance (SLSQP)."""
    cov = np.asarray(cov, dtype=float)
    n = cov.shape[0]
    scaled = cov / np.diag(cov).mean()          # daily variances are too small for the default tolerance
    res = optimize.minimize(
        lambda w: w @ scaled @ w, np.full(n, 1 / n), jac=lambda w: 2 * scaled @ w,
        method="SLSQP", bounds=[(0.0, 1.0)] * n,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)},
        options={"ftol": 1e-14, "maxiter": 500})
    if not res.success:
        raise RuntimeError(f"minimum-variance optimisation failed: {res.message}")
    w = np.clip(res.x, 0.0, None)
    return w / w.sum()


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


def rolling_risk_parity(asset_returns: pd.DataFrame, start: int, window: int = 250,
                        step: int = 60, solver=risk_parity_weights) -> pd.DataFrame:
    """Risk-parity (or `solver`) target weights for each day from row `start`, re-estimated every `step` days.

    The weights of day t use the `window` returns ending on day t-1 or earlier.
    """
    if not 0 < window <= start < len(asset_returns) or step < 1:
        raise ValueError("need 0 < window <= start < number of days, and step >= 1")
    dates = asset_returns.index[start:]
    weights = np.empty((len(dates), asset_returns.shape[1]))
    for i in range(0, len(dates), step):
        past = asset_returns.iloc[start + i - window:start + i]
        weights[i:i + step] = solver(past.cov().to_numpy())
    return pd.DataFrame(weights, index=dates, columns=asset_returns.columns)


def turnover(weights: pd.DataFrame, step: int) -> pd.Series:
    """One-way turnover, 0.5 * sum |w_new - w_old|, at each re-estimation after the first."""
    targets = weights.iloc[::step]
    return 0.5 * targets.diff().iloc[1:].abs().sum(axis=1)


def compare_rebalancing(asset_returns: pd.DataFrame, n_est: int, equal_weights: np.ndarray,
                        alpha: float = 0.01, window: int = 250,
                        step: int = 60) -> tuple[pd.DataFrame, pd.Series]:
    """Equal weight, fixed risk parity and rolling risk parity on the days after n_est.

    Returns (per-portfolio table, rolling portfolio returns). The series also covers
    the first n_est days, at the fixed risk-parity weights, so that the VaR models
    have a history to estimate on. Turnover counts changes of target weights only,
    not the daily trades that hold a target constant.
    """
    oos = asset_returns.iloc[n_est:]
    fixed = risk_parity_weights(asset_returns.iloc[:n_est].cov().to_numpy())
    rolling = rolling_risk_parity(asset_returns, n_est, window, step)
    book = {"Equal weight": np.asarray(equal_weights, dtype=float),
            "Risk parity (fixed)": fixed,
            "Risk parity (rolling)": rolling.to_numpy()}
    rows = {}
    for name, w in book.items():
        contrib = oos * w                                 # daily P&L of each position
        port = contrib.sum(axis=1)
        share = contrib.apply(lambda c: c.cov(port)) / port.var()
        rows[name] = {"daily_vol_%": 100 * port.std(),
                      "historical_var_%": -100 * port.quantile(alpha),
                      "worst_day_%": 100 * port.min(),
                      "largest_share_of_var_%": 100 * share.max(),
                      "smallest_share_of_var_%": 100 * share.min(),
                      "annual_one_way_turnover_%": 0.0}
    trades = turnover(rolling, step)
    if len(trades):
        rows["Risk parity (rolling)"]["annual_one_way_turnover_%"] = 100 * trades.mean() * 252 / step
    series = pd.concat([asset_returns.iloc[:n_est] @ fixed, (oos * rolling).sum(axis=1)])
    return pd.DataFrame(rows).T, series


def compare_min_variance(asset_returns: pd.DataFrame, n_est: int, equal_weights: np.ndarray,
                         alpha: float = 0.01, window: int = 250, step: int = 60) -> pd.DataFrame:
    """Minimum variance against equal weight and risk parity on the days after n_est.

    Fixed weights are set on the first n_est days; rolling ones are re-estimated every
    `step` days on the previous `window` days. No transaction costs.
    """
    oos = asset_returns.iloc[n_est:]
    est_cov = asset_returns.iloc[:n_est].cov().to_numpy()
    book = {"Equal weight": np.asarray(equal_weights, dtype=float)}
    trades = {}
    for label, solver in (("Risk parity", risk_parity_weights), ("Minimum variance", min_variance_weights)):
        book[f"{label} (fixed)"] = solver(est_cov)
        rolling = rolling_risk_parity(asset_returns, n_est, window, step, solver)
        book[f"{label} (rolling)"] = rolling.to_numpy()
        trades[f"{label} (rolling)"] = turnover(rolling, step)
    rows = {}
    for name, w in book.items():
        w = np.broadcast_to(w, oos.shape)
        port = (oos * w).sum(axis=1)
        t = trades.get(name)
        rows[name] = {"daily_vol_%": 100 * port.std(),
                      "historical_var_%": -100 * port.quantile(alpha),
                      "worst_day_%": 100 * port.min(),
                      "largest_weight_%": 100 * w.max(),
                      "mean_assets_held": float((w > 1e-4).sum(axis=1).mean()),
                      "annual_one_way_turnover_%": 0.0 if t is None or not len(t) else 100 * t.mean() * 252 / step}
    return pd.DataFrame(rows).T


def traded_weights(asset_returns: pd.DataFrame, weights) -> pd.Series:
    """One-way turnover needed at each close to get from the drifted book to the next target.

    `weights` are the targets held on each day (rows of `asset_returns`), or one
    constant vector. Over day t the positions drift to w_t (1 + r_t) / (1 + w_t' r_t);
    the trade at that close is 0.5 * sum |w_{t+1} - drifted_t|. It covers both the
    daily rebalancing and the changes of target.
    """
    w = pd.DataFrame(np.broadcast_to(weights, asset_returns.shape),
                     index=asset_returns.index, columns=asset_returns.columns)
    grown = w * (1 + asset_returns)
    drifted = grown.div(grown.sum(axis=1), axis=0)        # weights sum to one, so the sum is 1 + w'r
    return (0.5 * (w.shift(-1) - drifted).abs().sum(axis=1)).iloc[:-1]


def compare_costs(asset_returns: pd.DataFrame, n_est: int, equal_weights: np.ndarray,
                  cost_bps: float = 10.0, window: int = 250, step: int = 60) -> pd.DataFrame:
    """Annual turnover and transaction-cost drag of each allocation on the days after n_est.

    `cost_bps` is charged on the value of every purchase and every sale, so a
    one-way turnover u costs 2 * u * cost_bps. The first purchase of the book is
    left out: every allocation pays it once.
    """
    oos = asset_returns.iloc[n_est:]
    est_cov = asset_returns.iloc[:n_est].cov().to_numpy()
    book = {"Equal weight": np.asarray(equal_weights, dtype=float)}
    for label, solver in (("Risk parity", risk_parity_weights), ("Minimum variance", min_variance_weights)):
        book[f"{label} (fixed)"] = solver(est_cov)
        book[f"{label} (rolling)"] = rolling_risk_parity(asset_returns, n_est, window, step, solver).to_numpy()
    rows = {}
    for name, w in book.items():
        annual = 252 * traded_weights(oos, w).mean()
        rows[name] = {"annual_one_way_turnover_%": 100 * annual,
                      "cost_bps_per_side": cost_bps,
                      "annual_cost_drag_bps": 2 * annual * cost_bps}
    return pd.DataFrame(rows).T


def window_sensitivity(asset_returns: pd.DataFrame, n_est: int, windows=(125, 250, 500),
                       steps=(20, 60, 120), alpha: float = 0.01) -> pd.DataFrame:
    """Rolling risk parity and minimum variance for each look-back and re-estimation step.

    Every cell uses the same out-of-sample days (after n_est). Turnover includes
    the daily trades back to target.
    """
    oos = asset_returns.iloc[n_est:]
    rows = []
    for label, solver in (("Risk parity", risk_parity_weights), ("Minimum variance", min_variance_weights)):
        for window in windows:
            for step in steps:
                w = rolling_risk_parity(asset_returns, n_est, window, step, solver)
                port = (oos * w).sum(axis=1)
                rows.append({"allocation": label, "window": window, "step": step,
                             "daily_vol_%": 100 * port.std(),
                             "historical_var_%": -100 * port.quantile(alpha),
                             "worst_day_%": 100 * port.min(),
                             "annual_one_way_turnover_%": 100 * 252 * traded_weights(oos, w).mean()})
    return pd.DataFrame(rows).set_index(["allocation", "window", "step"])
