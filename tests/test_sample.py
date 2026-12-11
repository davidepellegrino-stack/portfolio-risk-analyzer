import pandas as pd
import pytest

from marketrisk import config as cfg, data, run, sample


def test_sample_has_the_download_layout_and_is_reproducible():
    raw = sample.sample_raw_prices()
    assert list(raw.columns) == list(cfg.TICKERS) + [cfg.FX_TICKER]
    assert raw.index.max() < pd.Timestamp(cfg.END_DATE)       # end excluded, as in yfinance
    assert (raw > 0).all().all()
    pd.testing.assert_frame_equal(raw, sample.sample_raw_prices())
    assert not raw.equals(sample.sample_raw_prices(seed=8))


def test_sample_has_correlated_fat_tailed_returns_and_enough_history():
    _, returns = data.prepare_market_data(sample.sample_raw_prices())
    port = data.portfolio_returns(returns, [1 / 8] * 8)
    assert len(port) > cfg.BURN_IN + 250
    assert returns["MC.PA"].corr(returns["SIE.DE"]) > 0.2
    assert port.kurt() > 1                                    # excess kurtosis


def test_sample_and_refresh_cannot_be_combined():
    assert run.parse_args(["--sample"]).sample
    with pytest.raises(SystemExit):
        run.parse_args(["--sample", "--refresh"])


def test_sample_run_is_offline_labelled_and_leaves_results_alone(tmp_path, monkeypatch):
    for attr in ("DATA_DIR", "TABLES_DIR", "FIGURES_DIR", "SAMPLE_DIR"):
        monkeypatch.setattr(cfg, attr, tmp_path / attr.lower())

    def no_download(*args, **kwargs):
        raise AssertionError("the sample run must not download")

    monkeypatch.setattr(data, "download_prices", no_download)
    run.main(synthetic=True)

    written = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert len(written) == 14                                  # 11 tables, 3 figures
    assert all(p.is_relative_to(cfg.SAMPLE_DIR) and p.name.startswith("synthetic_")
               for p in written)
    scen = pd.read_csv(cfg.SAMPLE_DIR / "tables" / "synthetic_stress_scenarios.csv")
    assert scen["scenario"].str.startswith("synthetic returns").all()
