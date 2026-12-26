# Market Risk Engine: VaR and Expected Shortfall, backtested out of sample

[![CI](https://github.com/davidepellegrino-stack/portfolio-risk-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/davidepellegrino-stack/portfolio-risk-analyzer/actions/workflows/ci.yml)

**The main results with charts, in two minutes: [davide-pellegrino.github.io/market-risk-engine](https://davide-pellegrino.github.io/market-risk-engine/)**

Five ways to forecast one-day 99% VaR and 97.5% Expected Shortfall for an equity portfolio, each tested against 2,028 days of realised P&L with the backtests a bank's model validation team would run.

**Result.** The two normal models are rejected: 44 exceedances where 20 are expected. Plain historical simulation is rejected too. GARCH with Student-t tails and filtered historical simulation get the number of exceedances right (24 and 20), but their exceedances still cluster in March 2020 and April 2025, so neither passes every test cleanly.

![Daily P&L against the 99% VaR forecast of each model, exceedances in red](results/figures/var_backtests.png)

## Portfolio and data

Eight large caps at equal weight: Apple, Microsoft, ASML (Nasdaq listing), LVMH, Sanofi, Siemens, BNP Paribas, TotalEnergies. P&L is measured in EUR, so the three USD positions carry EUR/USD risk. Daily adjusted closes from Yahoo Finance, 5 January 2015 to 30 October 2026, on the Euronext Paris calendar.

The first 1,000 days are used for estimation only. Every model then forecasts each of the next 2,028 days (29 November 2018 to 30 October 2026) using data up to the day before.

## Models

| Model | Volatility | Tail |
|---|---|---|
| Historical simulation | none: last 500 returns, equally weighted | empirical |
| Normal (rolling) | 250-day standard deviation | normal |
| EWMA normal | RiskMetrics, λ = 0.94 | normal |
| GARCH-t | GARCH(1,1), re-estimated every 20 days on 1,000 days | Student-t, ν estimated |
| Filtered HS | same GARCH(1,1) | empirical, from standardised residuals |

## Backtest results

99% VaR, 2,028 out-of-sample days, 20.3 exceedances expected. p-values below 0.05 reject the model.

| | Hist. sim. | Normal | EWMA normal | GARCH-t | Filtered HS |
|---|---|---|---|---|---|
| Exceedances | 31 | 44 | 44 | 24 | **20** |
| Kupiec coverage, p | 0.026 | <0.001 | <0.001 | 0.420 | **0.950** |
| Christoffersen independence, p | 0.001 | <0.001 | 0.084 | 0.031 | 0.014 |
| Conditional coverage, p | <0.001 | <0.001 | <0.001 | 0.071 | 0.050 |
| Dynamic quantile (4 lags + VaR), p | <0.001 | <0.001 | <0.001 | <0.001 | <0.001 |
| Dynamic quantile, Monte Carlo p | <0.001 | <0.001 | <0.001 | 0.009 | 0.003 |
| Worst 250-day window, exceedances | 14 | 17 | 13 | 11 | 10 |
| Share of 250-day windows in Basel red zone | 12.4% | 24.4% | 4.4% | 1.9% | 0.1% |
| ES test Z2 (97.5%) | −0.30 | −0.65 | −0.65 | −0.18 | **−0.06** |
| Z2 simulated p-value | 0.046 | <0.001 | <0.001 | 0.11 | **0.34** |
| Z2 simulated 5% critical value | −0.29 | −0.23 | −0.23 | −0.25 | −0.24 |
| Quantile loss, ×10⁻⁴ (lower is better) | 5.40 | 5.41 | 4.40 | 4.14 | **4.09** |
| FZ0 loss for VaR and ES (lower is better) | −3.253 | −3.220 | −3.417 | −3.480 | −3.480 |
| Average 99% VaR | 3.28% | 2.80% | 2.64% | 2.93% | 3.05% |

What the table says:

1. **The normal tail is the problem, not only the volatility.** EWMA volatility reacts within days and nearly removes the clustering (independence p = 0.08), yet it still has 44 exceedances. A fast volatility with a normal quantile is too low at 99%.
2. **Historical simulation is slow, not cheap.** It has the highest average VaR and still fails, because the VaR is flat going into a crisis and stays high for two years after it. On 12 March 2020 the portfolio lost 10.5%; historical simulation forecast 3.1%, filtered HS 8.8%.
3. **Capital is not the trade-off.** Filtered HS has a lower average VaR than historical simulation (3.05% against 3.28%) and spends less time outside the green zone (24% of 250-day windows against 37%). It puts the capital on the right days.
4. **No model is clean.** Filtered HS has exactly the expected number of exceedances, but independence is rejected (p = 0.014): several exceedances come on consecutive days at the start of each shock, before GARCH volatility has caught up. Conditional coverage sits on the 5% line (p = 0.0497). The dynamic quantile test, which also looks at lags two to four and at the VaR level, rejects all five. For GARCH-t and filtered HS the VaR level is not the issue (with the intercept and VaR alone, p = 0.71 and 0.93): the rejection comes from the lags. The chi-squared p-value rests on very few pairs of exceedances at 99% and is far too small here. Drawing the exceedances as i.i.d. Bernoulli(1%) against each observed VaR series (10,000 draws) puts the 5% critical value between 16.7 and 17.0, against 12.6 for chi-squared with 6 degrees of freedom; in a separate check on the GARCH-t VaR series (20,000 draws), the nominal 5% chi-squared test rejected a correct model 9.4% of the time and the nominal 1% test 5.0%. With simulated p-values all five are still rejected, but for GARCH-t (p = 0.009) and filtered HS (p = 0.003) the evidence is much weaker than the chi-squared values below 0.001 suggest.
5. **A fixed Z2 threshold was too lenient here.** The usual rule of thumb (reject below −0.7) passes all five models. Simulating Z2 under each model's own predictive distribution (10,000 draws of the 2,028 days, one-sided) puts the 5% critical value between −0.23 and −0.29: both normal models are rejected (p < 0.001), and historical simulation only marginally (p = 0.046). GARCH-t and filtered HS are not rejected. With about 50 expected tail observations, not rejecting does not prove a model right. The power of the test shows what it can see. If the forecast volatility were too low by a share u (true returns are the model's draws divided by 1 − u, same shape), the 5% test would reject this often:

   | Volatility too low by | Hist. sim. | Normal | EWMA normal | GARCH-t | Filtered HS |
   |---|---|---|---|---|---|
   | 5% | 38% | 58% | 58% | 37% | 42% |
   | 10% | 82% | 98% | 98% | 87% | 84% |
   | 20% or more | >99.9% | >99.9% | >99.9% | >99.9% | >99.9% |

   So for GARCH-t and filtered HS, an error of 10% would probably have been detected, while one of 5% would more often than not go unnoticed. The two normal models have the same power because Z2 does not change when returns and forecasts are rescaled together, day by day; their thinner tails make Z2 less noisy. This covers a constant scale error only, not a wrong tail shape or an error that appears only in crises ([es_z2_power.csv](results/tables/es_z2_power.csv); 10,000 draws, with a rejection rate of about 5% at u = 0).

![Exceedances over the trailing 250 days against the Basel zones](results/figures/traffic_light.png)

### Does a Cornish-Fisher correction rescue the normal model?

A common fix for the normal tail is to keep the same volatility and adjust the quantile for skewness and excess kurtosis (from the last 250 days). Two side comparisons, not among the five models, so they have no simulated p-values: one on the rolling volatility, one on EWMA, where the moments come from the standardised returns r/σ.

| | Normal | + Cornish-Fisher | EWMA normal | + Cornish-Fisher |
|---|---|---|---|---|
| Exceedances (20.3 expected) | 44 | 26 | 44 | 22 |
| Kupiec coverage, p | <0.001 | 0.22 | <0.001 | 0.70 |
| Christoffersen independence, p | <0.001 | <0.001 | 0.08 | 0.24 |
| Dynamic quantile, χ² p | <0.001 | <0.001 | <0.001 | 0.077 |
| ES test Z2 (97.5%) | −0.65 | −0.10 | −0.65 | −0.06 |
| Quantile loss, ×10⁻⁴ | 5.41 | 5.10 | 4.40 | 4.32 |
| FZ0 loss | −3.220 | −3.310 | −3.417 | −3.446 |
| Average 99% VaR | 2.80% | 3.78% | 2.64% | 3.45% |

On the rolling volatility, coverage improves but the exceedances still cluster, because the volatility is the same slow one. Correcting the tail of the EWMA model addresses both problems: coverage, independence and the dynamic quantile test are not rejected at 5% (the last only narrowly, on one sample). That does not make it the best forecast. Both scoring losses are still worse than for GARCH-t (4.14, −3.480) and filtered HS (4.09, −3.480), and its average VaR (3.45%) is higher than theirs (2.93% and 3.05%).

The sample moments sometimes fall outside the region where the expansion is monotone, so it is not a valid quantile function on those days: 47 of 2,028 days on the rolling volatility (1 of the 26 exceedances) and 30 on EWMA (none of the 22). The forecasts are kept as they are. Excess kurtosis reaches 18 on raw returns and 6 on standardised ones, both far from the near-normal case the expansion is built for.

## Stress tests

VaR describes ordinary bad days. These are the losses of today's portfolio through past episodes:

| Scenario | Trading days | Portfolio | Worst position |
|---|---|---|---|
| COVID crash, 19 Feb to 23 Mar 2020 | 24 | −31.9% | BNP Paribas −52.6% |
| 2022 rate shock, Jan to Sep 2022 | 193 | −16.5% | ASML −39.3% |
| Tariff shock, 2 to 8 Apr 2025 | 5 | −13.4% | Apple −23.4% |

Worst realised losses: −10.5% in one day, −20.9% in five, −28.3% in ten (all March 2020). Historical 99% VaR calibrated on the worst 250-day period (to 18 March 2020) is 8.0%, against 2.1% on the latest 250 days.

## Where the risk sits

Every position is 12.5% of the portfolio, but ASML carries 19% of the normal VaR and Sanofi 5%. In the worst 2.5% of days the ranking changes: BNP Paribas is the largest contributor to ES (15.6%), and TotalEnergies contributes 13.4% of ES against 10.3% of VaR. Volatility and tail behaviour are different things.

![Weight against share of VaR and share of ES for each position](results/figures/risk_contributions.png)

### Would risk parity fix it?

Equal weight is not equal risk. Equal-risk-contribution weights (each position contributes the same share of portfolio variance, hence of normal VaR; solved as in Spinu, 2013) were set on the 1,000 estimation days only and then held fixed over the 2,028 out-of-sample days, like the equal-weight portfolio.

| | Equal weight | Risk parity |
|---|---|---|
| Lowest / highest weight | 12.5% / 12.5% | 10.9% (ASML) / 14.4% (Sanofi) |
| Largest share of variance, estimation days | 14.4% (ASML) | 12.5% (all) |
| Largest share of variance, out of sample | 19.2% (ASML) | 16.8% (ASML) |
| Smallest share of variance, out of sample | 5.1% (Sanofi) | 6.4% (Sanofi) |
| Daily volatility, out of sample | 1.249% | 1.223% |
| Historical 99% VaR, out of sample | 3.30% | 3.24% |
| Worst day | −10.49% | −10.47% |

The correction is small because the eight stocks have similar volatilities, and it does not last: ASML and Sanofi keep the same ranking out of sample, because their volatilities and correlations moved after the weights were set. Risk parity lowers the VaR by 2%, not the March 2020 loss. It balances variance, not the tail (see the ES shares above), and with covariances from 1,000 days it would have to be re-estimated ([risk_parity_weights.csv](results/tables/risk_parity_weights.csv), [risk_parity_portfolio.csv](results/tables/risk_parity_portfolio.csv)).

**Parity in the tail instead.** The same construction with historical 97.5% ES in place of variance (ES is also homogeneous of degree 1; minimised in the Rockafellar-Uryasev form, smoothed) gives each position the same share of the losses on the worst days. Weights again use the 1,000 estimation days only:

| | Equal weight | Variance parity | ES parity |
|---|---|---|---|
| Largest / smallest share of ES, estimation days | 15.2% / 10.3% | 13.7% / 11.5% | 12.6% / 12.5% |
| Largest / smallest share of ES, out of sample | 15.6% / 5.4% | 14.5% / 7.6% | 14.2% / 8.0% |
| Daily volatility, out of sample | 1.249% | 1.223% | 1.218% |
| Historical 97.5% ES, out of sample | 3.72% | 3.66% | 3.64% |
| Historical 99% VaR, out of sample | 3.30% | 3.24% | 3.20% |
| Worst day | −10.49% | −10.47% | −10.44% |

Targeting the tail changes little: no weight differs from variance parity by more than about 1 point, ES out of sample is 0.02 points lower, and the balance achieved on the estimation days is mostly lost afterwards. The 1,000 days hold only 25 tail days for eight weights, so the ES weights are much noisier than the covariance ones. For the same reason there is no rolling version on 250 days, which would have about six ([tail_risk_parity.csv](results/tables/tail_risk_parity.csv)).

**How noisy are the weights?** Resampling the 1,000 estimation days with replacement 500 times (iid draws, so volatility clustering is ignored) and refitting both rules each time gives a standard deviation per weight of 0.47 points on average for variance parity and 1.21 for ES parity, about 2.6 times more. The largest gap between the two rules in the original sample (1.01 points) is smaller than the ES-parity standard deviation of every one of the eight stocks, so on this sample the two sets of weights cannot be told apart. The 5-95% range of the ES weights is 2.6 to 4.4 points wide per stock, against 1.2 to 1.9 for variance parity ([parity_weight_bootstrap.csv](results/tables/parity_weight_bootstrap.csv)). Drawing 20-day blocks instead (circular block bootstrap, which keeps volatility clustering inside each draw) leaves the picture about the same: mean standard deviation 0.57 points for variance parity and 1.22 for ES parity (2.1 times), ES-parity ranges 2.4 to 4.8 points wide, and the gap between the two rules is still below the ES-parity standard deviation for all eight stocks ([parity_weight_bootstrap_block.csv](results/tables/parity_weight_bootstrap_block.csv)). Blocks of 20 days are a convention, not tuned.

**Is the out-of-sample ES gap more than noise?** Resampling the 2,028 out-of-sample days in 20-day blocks 1,000 times (the same days for all three portfolios, weights fixed, historical 97.5% ES recomputed on each draw) puts the 5-95% range of each ES at roughly 2.8 to 4.6%. The gaps are much tighter because the portfolios hold the same stocks: variance parity is 0.06 points below equal weight (range -0.10 to -0.02, below zero in 98% of draws), ES parity is 0.08 below equal weight (-0.13 to -0.03, 99.9%), but ES parity against variance parity is -0.02 (-0.05 to +0.01, 82%), so the extra tail targeting cannot be told from variance parity on this sample. This shows only sampling noise of the 2,028 days for one fixed set of weights, one path of history, not the error in the weights themselves ([oos_es_bootstrap.csv](results/tables/oos_es_bootstrap.csv)).

**Re-estimating the weights** every 60 trading days on the previous 250 (returns up to the day before only) makes the balance hold better on the same 2,028 days:

| | Equal weight | Fixed risk parity | Rolling risk parity |
|---|---|---|---|
| Largest / smallest share of variance | 19.2% / 5.1% | 16.8% / 6.4% | 13.5% / 11.7% |
| Daily volatility | 1.249% | 1.223% | 1.162% |
| Historical 99% VaR | 3.30% | 3.24% | 3.08% |
| Worst day | −10.49% | −10.47% | −10.55% |
| One-way turnover of target weights, per year | 0% | 0% | 14% |

The five models, backtested on the rolling portfolio (20.3 exceedances expected), say the same things as before: GARCH-t has 23 exceedances (24 with equal weight) and filtered HS 21 (20), the rolling and EWMA normals still fail coverage (37 and 45), and the independence test rejects the same four models at 5%. Better weights lower ordinary volatility; they do not make the VaR models better and did not reduce the worst day. Turnover here counts changes of target only; the daily trades and their cost are below ([risk_parity_rolling.csv](results/tables/risk_parity_rolling.csv), [risk_parity_rolling_backtest.csv](results/tables/risk_parity_rolling_backtest.csv)).

**What does minimum variance give instead?** Long-only weights with the smallest covariance-matrix variance, fixed or re-estimated on the same schedule, on the same 2,028 days:

| | Equal weight | Fixed risk parity | Rolling risk parity | Fixed min. variance | Rolling min. variance |
|---|---|---|---|---|---|
| Daily volatility | 1.249% | 1.223% | 1.162% | 1.107% | 1.098% |
| Historical 99% VaR | 3.30% | 3.24% | 3.08% | 3.04% | 3.04% |
| Worst day | −10.49% | −10.47% | −10.55% | −10.43% | −10.99% |
| Largest weight (target) | 12.5% | 14.4% | 25.5% | 28.1% | 68.6% |
| Stocks held, on average | 8 | 8 | 8 | 8 | 6.1 |
| One-way turnover of target weights, per year | 0% | 0% | 14% | 0% | 52% |

Minimum variance does lower ordinary volatility (by about 12% against equal weight). Re-estimating it adds almost nothing to that: the VaR is the same, the worst day is half a point worse, one stock reaches 69% of the book at some point and the targets trade almost four times as much as rolling risk parity. No transaction costs are charged in this table ([min_variance.csv](results/tables/min_variance.csv)).

**What does the trading cost?** Holding any target constant means trading every day: positions drift with returns and are brought back at the close. Counting those trades and the changes of target, on the same days, at an assumed 10 bp of the value of every purchase and sale (`COST_BPS`, not a measured spread):

| | Equal weight | Fixed risk parity | Rolling risk parity | Fixed min. variance | Rolling min. variance |
|---|---|---|---|---|---|
| One-way turnover, per year | 136% | 135% | 144% | 126% | 162% |
| Cost, bp per year | 27 | 27 | 29 | 25 | 32 |

Most of the trading is daily rebalancing, which every portfolio pays, equal weight included. Against equal weight, rolling risk parity costs under 2 bp a year more and rolling minimum variance about 5 bp more. The cost is linear in the assumed rate and ignores market impact and taxes such as the French financial transaction tax ([transaction_costs.csv](results/tables/transaction_costs.csv)).

**Does the 250 / 60 day choice matter?** Both rolling allocations were re-run with look-backs of 125, 250 and 500 days, re-estimated every 20, 60 or 120 days, on the same 2,028 days (turnover includes the daily trades):

| Range over the nine settings | Rolling risk parity | Rolling min. variance |
|---|---|---|
| Daily volatility | 1.15% to 1.16% | 1.07% to 1.10% |
| Historical 99% VaR | 3.00% to 3.10% | 2.78% to 3.05% |
| Worst day | −10.62% to −10.49% | −11.07% to −10.64% |
| One-way turnover, per year | 137% to 163% | 133% to 244% |

The conclusions for risk parity do not depend on the choice: every setting has lower volatility and VaR than equal weight (1.249%, 3.30%) and none improves the worst day. Minimum variance has the lower volatility in all nine, but its VaR and trading move more with the settings, and its best cell would be picked with hindsight, so 250 / 60 stays as the reported case ([window_sensitivity.csv](results/tables/window_sensitivity.csv)).

## Run it

```bash
git clone https://github.com/davidepellegrino-stack/portfolio-risk-analyzer.git
cd portfolio-risk-analyzer
pip install -e ".[dev]"
python -m marketrisk.run      # downloads data once, writes results/ (about 40 seconds)
pytest -q                     # 96 tests, no network
```

No connection, or Yahoo Finance unavailable? `python -m marketrisk.run --sample` runs the same pipeline on synthetic prices generated by `sample.py` (fixed seed; one fat-tailed GARCH factor plus noise). It checks that the code runs, nothing else: **its numbers say nothing about these eight stocks or about which model is better**. It writes to `outputs/sample/` (ignored by git), prefixes every table and figure with `synthetic_`, watermarks the figures and leaves `results/` and the price cache untouched. It is never used as a silent fallback.

The download is checked before it is cached: if any series has a price on fewer than 90% of the rows (yfinance returns a failed ticker as an empty column), the run stops and names it. A cached file is checked the same way when read.

Yahoo Finance revises adjusted prices when dividends are paid, so a fresh download can move the figures slightly.

```
src/marketrisk/
  config.py        every parameter that affects a result
  data.py          EUR conversion, calendar, simple returns, portfolio P&L
  sample.py        synthetic prices for the offline --sample run
  models.py        the five VaR / ES forecasters, plus the Cornish-Fisher comparison
  backtest.py      Kupiec, Christoffersen, DQ, traffic light, Z2 and its power, scoring losses
  simulate.py      draws from each model's predictive distribution, for the Z2 p-value
  stress.py        historical scenarios, worst losses, stressed VaR
  attribution.py   component VaR and component ES
  allocation.py    variance-parity, ES-parity and minimum-variance weights, turnover, trading costs
  run.py           end-to-end pipeline
tests/             known answers, hand calculations, no-look-ahead checks
results/           tables and figures from the run described above
```

`results/tables/portfolio_returns.csv` holds the daily return of the portfolio next to the forecasts in `forecasts.csv`, so anyone can count the exceedances again. The returns come from a new download on 24 December 2026 and give the same count for all five models.

## Tests

The tests check numbers, not only that the code runs:

- Kupiec and Christoffersen statistics against hand calculations; the traffic light against the Basel table (4 / 5 / 9 / 10 exceedances).
- Dynamic quantile: equals the coverage score test with no lags and a flat VaR; catches exceedances two days apart, or tied to the VaR level, that the other tests miss.
- Student-t ES against numerical integration of the density.
- No look-ahead: changing future returns leaves every past forecast unchanged, for all five models and the Cornish-Fisher comparisons.
- Cornish-Fisher: normal values when skew and excess kurtosis are zero; the closed-form ES matches numerical integration; the monotonicity check agrees with a grid.
- On simulated normal data the true model passes every backtest, and an ES forecast cut in half is rejected by Z2.
- Monte Carlo DQ: p-value bounds and reproducibility; paired exceedances are rejected, randomly placed ones are not.
- Simulated Z2: each sampler breaches its own VaR 2.5% of the time; a model with 30% too little volatility is rejected; historical simulation draws only from past returns.
- Z2 power: rejects 5% of correct paths, rises with the volatility error, and exceeds 99% for a 30% error on 1,000 days.
- Download check: a failed ticker is named and nothing is cached; a failed `--refresh` keeps the old cache; holiday gaps pass.
- Component VaR and component ES add up to the portfolio totals.
- Risk parity: equal risk contributions at the solution, inverse-volatility weights for uncorrelated assets, the two-asset closed form, invalid covariances rejected; the weights use only the estimation days.
- ES parity: equal shares of ES at the solution, close to variance parity for Gaussian returns, less weight on an asset with crashes, weights use only the estimation days.
- Minimum variance: the two-asset closed form and the long-only corner solution; never above the variance of equal weight or risk parity.
- Trading costs: drift trades checked by hand on two assets; no trades when all assets move together; a change of target is counted once.
- Window sensitivity: a grid cell equals a direct rolling run; a look-back longer than the estimation sample is rejected.
- Offline sample: same layout as the download, reproducible from the seed; a full `--sample` run writes only labelled files outside `results/` and never touches the price cache or the network.

## Limitations

- **Equities only, linear positions.** No options, rates or credit, so there is no revaluation step and no non-linear risk.
- **One volatility for the whole portfolio.** GARCH is fitted to portfolio P&L at fixed weights. If the weights change, the model has to be re-estimated; a multivariate model (DCC, or FHS asset by asset) would avoid that.
- **One-day horizon.** A 10-day figure would need overlapping returns or square-root-of-time scaling, and each has its own problems.
- **Closing times differ.** US stocks close four and a half hours after Paris, and the Yahoo EUR/USD fix is not taken at either close. Correlations between the US and European positions are therefore understated at daily frequency.
- **Hypothetical P&L only.** Fixed weights, no intraday trading, no fees. Basel backtesting uses both hypothetical and actual P&L.
- **The Z2 p-value treats the forecasts as given.** It draws each day from the predictive distribution with the estimated parameters, so estimation error is not included. For historical and filtered historical simulation that distribution is a bootstrap of the window, which cannot produce a loss larger than the worst one in it (before rescaling by volatility).
- **About 20 exceedances** in eight years. All coverage tests have low power at 99%.

## References

- Acerbi, C. and Szekely, B. (2014). Backtesting Expected Shortfall. *Risk*, December.
- Barone-Adesi, G., Giannopoulos, K. and Vosper, L. (1999). VaR without correlations for portfolios of derivative securities. *Journal of Futures Markets* 19(5).
- Basel Committee on Banking Supervision (1996). Supervisory framework for the use of backtesting in conjunction with the internal models approach to market risk capital requirements.
- Basel Committee on Banking Supervision (2019). Minimum capital requirements for market risk.
- Christoffersen, P. (1998). Evaluating interval forecasts. *International Economic Review* 39(4).
- Engle, R. and Manganelli, S. (2004). CAViaR: conditional autoregressive Value at Risk by regression quantiles. *Journal of Business & Economic Statistics* 22(4).
- Cornish, E. and Fisher, R. (1938). Moments and cumulants in the specification of distributions. *Revue de l'Institut International de Statistique* 5(4).
- Fissler, T. and Ziegel, J. (2016). Higher order elicitability and Osband's principle. *Annals of Statistics* 44(4).
- Kupiec, P. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives* 3(2).
- Maillard, D. (2012). A user's guide to the Cornish Fisher expansion. SSRN working paper 1997178.
- McNeil, A., Frey, R. and Embrechts, P. (2015). *Quantitative Risk Management*, revised edition. Princeton University Press.
- Patton, A., Ziegel, J. and Chen, R. (2019). Dynamic semiparametric models for expected shortfall (and Value-at-Risk). *Journal of Econometrics* 211(2).
- Rockafellar, R. T. and Uryasev, S. (2000). Optimization of conditional value-at-risk. *Journal of Risk* 2(3).
- Spinu, F. (2013). An algorithm for computing risk parity weights. SSRN working paper 2297383.

## Author

Davide Pellegrino · M2 Financial Economics, Université Paris 1 Panthéon-Sorbonne · [LinkedIn](https://www.linkedin.com/in/pellegrino-davide/)

Other projects: [Sanctions and privacy coins (M1 thesis)](https://github.com/davidepellegrino-stack/sanctions-privacy-coins) · [Credit scoring model](https://github.com/davidepellegrino-stack/credit-scoring-model)
