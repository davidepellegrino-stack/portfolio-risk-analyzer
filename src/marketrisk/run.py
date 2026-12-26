"""End-to-end run: python -m marketrisk.run

--refresh downloads the prices again. --sample runs offline on synthetic prices
and writes labelled files to outputs/sample/, leaving results/ untouched.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import allocation, attribution, backtest, config as cfg, data, models, plots, sample, simulate, stress


def output_paths(synthetic: bool):
    """(tables dir, figures dir, file-name prefix, figure watermark) for a run."""
    if synthetic:
        return cfg.SAMPLE_DIR / "tables", cfg.SAMPLE_DIR / "figures", "synthetic_", sample.LABEL
    return cfg.TABLES_DIR, cfg.FIGURES_DIR, "", None


def main(refresh: bool = False, synthetic: bool = False) -> None:
    tables_dir, figures_dir, prefix, watermark = output_paths(synthetic)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    scenarios = cfg.STRESS_SCENARIOS

    if synthetic:
        print(f"*** {sample.LABEL} ***")
        # Never written to the price cache, so a later normal run cannot pick it up.
        prices, asset_returns = data.prepare_market_data(sample.sample_raw_prices())
        # The windows keep their dates, but nothing historical happens in them here.
        scenarios = {f"synthetic returns, {a} to {b}": (a, b) for a, b in scenarios.values()}
    else:
        prices, asset_returns = data.load_market_data(refresh)
    weights = np.full(len(cfg.TICKERS), 1 / len(cfg.TICKERS))
    port = data.portfolio_returns(asset_returns, weights)
    print(f"{len(port)} daily returns, {port.index[0].date()} to {port.index[-1].date()}, in {cfg.BASE_CCY}")

    residuals: dict = {}
    forecasts, garch_params = models.run_all(port, residuals=residuals)
    oos = next(iter(forecasts.values())).index
    print(f"Out-of-sample: {len(oos)} days from {oos[0].date()}")

    samplers = simulate.model_samplers(port, forecasts, garch_params, residuals)
    results = backtest.backtest_all(port, forecasts, samplers)
    # Side comparisons, not among the five models: normal tails corrected on the
    # same volatility, rolling and EWMA.
    cf = {"Cornish-Fisher (rolling)": models.cornish_fisher_rolling(port),
          "Cornish-Fisher (EWMA)": models.ewma_cornish_fisher(port)}
    cf_results = backtest.backtest_all(port, {
        "Normal (rolling)": forecasts["Normal (rolling)"],
        "Cornish-Fisher (rolling)": cf["Cornish-Fisher (rolling)"],
        "EWMA normal": forecasts["EWMA normal"],
        "Cornish-Fisher (EWMA)": cf["Cornish-Fisher (EWMA)"]})
    cf_results.to_csv(tables_dir / f"{prefix}cornish_fisher.csv", float_format="%.4f")
    print("\nCornish-Fisher\n", cf_results.T, sep="")
    for name, f in cf.items():
        print(f"\n{name}: {int((~f['monotone']).sum())} of {len(f)} days outside the monotone domain",
              f[["skew", "exkurt"]].describe(), sep="\n")

    # How large a volatility error would the Z2 test notice on this sample?
    power = pd.DataFrame({name: backtest.es_z2_power(f["var_975"], f["es_975"], cfg.ES_ALPHA,
                                                     samplers[name])
                          for name, f in forecasts.items()}).rename_axis("vol_understatement")
    power.to_csv(tables_dir / f"{prefix}es_z2_power.csv", float_format="%.4f")
    print("\nZ2 power (5% test)\n", power.T, sep="")

    results.to_csv(tables_dir / f"{prefix}backtest_summary.csv", float_format="%.4f")
    pd.concat(forecasts, axis=1).to_csv(tables_dir / f"{prefix}forecasts.csv", float_format="%.6f")
    # The realised returns the forecasts are tested on, so that every breach can be checked.
    port.loc[oos].rename_axis("Date").to_csv(tables_dir / f"{prefix}portfolio_returns.csv", float_format="%.6f")
    garch_params.to_csv(tables_dir / f"{prefix}garch_parameters.csv", float_format="%.4f")

    scen = stress.historical_scenarios(asset_returns, weights, scenarios)
    worst = stress.worst_losses(port)
    svar = pd.Series(stress.stressed_var(port), name="value")
    comp_var = attribution.component_var(asset_returns.loc[oos], weights)
    comp_es = attribution.component_es(asset_returns.loc[oos], weights)
    scen.to_csv(tables_dir / f"{prefix}stress_scenarios.csv", float_format="%.2f")
    worst.to_csv(tables_dir / f"{prefix}worst_losses.csv", float_format="%.2f")
    svar.to_csv(tables_dir / f"{prefix}stressed_var.csv")
    comp_var.join(comp_es.drop(columns="weight_%")).to_csv(
        tables_dir / f"{prefix}risk_contributions.csv", float_format="%.3f")

    # Would risk parity change where the risk sits? Weights from the estimation days only.
    rp_assets, rp_port = allocation.compare_allocations(asset_returns, cfg.BURN_IN, weights, cfg.VAR_ALPHA)
    rp_assets.to_csv(tables_dir / f"{prefix}risk_parity_weights.csv", float_format="%.3f")
    rp_port.to_csv(tables_dir / f"{prefix}risk_parity_portfolio.csv", float_format="%.3f")

    # Parity in the tail instead of in variance.
    tail = allocation.compare_tail_parity(
        asset_returns, cfg.BURN_IN, weights, cfg.ES_ALPHA, cfg.VAR_ALPHA)
    tail.to_csv(tables_dir / f"{prefix}tail_risk_parity.csv", float_format="%.3f")
    print("\nTail risk parity\n", tail, sep="")

    # How much of the difference between the two parity rules is sampling noise?
    noise = allocation.bootstrap_parity_weights(asset_returns.iloc[:cfg.BURN_IN], cfg.ES_ALPHA, n_boot=500)
    noise.to_csv(tables_dir / f"{prefix}parity_weight_bootstrap.csv", float_format="%.3f")
    print("\nBootstrap of parity weights (500 draws of the estimation days)\n", noise, sep="")
    # Same, drawing 20-day blocks so volatility clustering stays inside each draw.
    noise_block = allocation.bootstrap_parity_weights(
        asset_returns.iloc[:cfg.BURN_IN], cfg.ES_ALPHA, n_boot=500, block=cfg.BOOT_BLOCK)
    noise_block.to_csv(tables_dir / f"{prefix}parity_weight_bootstrap_block.csv", float_format="%.3f")
    print(f"\nBlock bootstrap of parity weights (blocks of {cfg.BOOT_BLOCK} days)\n", noise_block, sep="")

    # And is the out-of-sample ES difference between the allocations more than noise?
    oos_es = allocation.bootstrap_oos_es(
        asset_returns, cfg.BURN_IN, weights, cfg.ES_ALPHA, n_boot=1000, block=cfg.BOOT_BLOCK)
    oos_es.to_csv(tables_dir / f"{prefix}oos_es_bootstrap.csv", float_format="%.3f")
    print("\nBlock bootstrap of the out-of-sample ES (1,000 draws)\n", oos_es, sep="")

    # The same idea with the weights re-estimated, and its VaR backtest through the five models.
    roll_port, roll_series = allocation.compare_rebalancing(
        asset_returns, cfg.BURN_IN, weights, cfg.VAR_ALPHA, cfg.ERC_WINDOW, cfg.ERC_STEP)
    roll_backtest = backtest.backtest_all(roll_series, models.run_all(roll_series)[0])
    roll_port.to_csv(tables_dir / f"{prefix}risk_parity_rolling.csv", float_format="%.3f")
    roll_backtest.to_csv(tables_dir / f"{prefix}risk_parity_rolling_backtest.csv", float_format="%.4f")
    print("\nRolling risk parity\n", roll_port.T, "\n\n", roll_backtest.T, sep="")

    # Minimum variance: the other covariance-only allocation, to see what risk parity gives up.
    minvar = allocation.compare_min_variance(
        asset_returns, cfg.BURN_IN, weights, cfg.VAR_ALPHA, cfg.ERC_WINDOW, cfg.ERC_STEP)
    minvar.to_csv(tables_dir / f"{prefix}min_variance.csv", float_format="%.3f")
    print("\nMinimum variance (out of sample)\n", minvar.T, sep="")

    # What the trading behind each allocation costs, daily rebalancing included.
    costs = allocation.compare_costs(
        asset_returns, cfg.BURN_IN, weights, cfg.COST_BPS, cfg.ERC_WINDOW, cfg.ERC_STEP)
    costs.to_csv(tables_dir / f"{prefix}transaction_costs.csv", float_format="%.3f")
    print("\nTransaction costs (out of sample)\n", costs.T, sep="")

    # Do the rolling results depend on the 250 / 60 day choice?
    sens = allocation.window_sensitivity(asset_returns, cfg.BURN_IN, alpha=cfg.VAR_ALPHA)
    sens.to_csv(tables_dir / f"{prefix}window_sensitivity.csv", float_format="%.3f")
    print("\nWindow sensitivity\n", sens, sep="")

    plots.plot_var_backtests(port, forecasts, figures_dir / f"{prefix}var_backtests.png", watermark)
    plots.plot_traffic_light(port, forecasts, figures_dir / f"{prefix}traffic_light.png", watermark)
    plots.plot_risk_contributions(comp_var, comp_es,
                                  figures_dir / f"{prefix}risk_contributions.png", watermark)

    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("\nBacktest\n", results.T, "\n\nScenarios\n", scen, "\n\nWorst losses\n", worst,
          "\n\nStressed VaR\n", svar, "\n\nRisk parity, per asset\n", rp_assets, "\n\nRisk parity, portfolio (out of sample)\n", rp_port, "\n\nContributions\n", comp_var.join(comp_es.drop(columns="weight_%")),
          "\n\nGARCH params (first, last)\n", garch_params.iloc[[0, -1]], sep="")
    if synthetic:
        print(f"\n*** {sample.LABEL} *** written to {tables_dir.parent}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m marketrisk.run")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--refresh", action="store_true", help="download the prices again")
    source.add_argument("--sample", action="store_true",
                        help="run offline on synthetic prices (not market data)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    main(refresh=args.refresh, synthetic=args.sample)
