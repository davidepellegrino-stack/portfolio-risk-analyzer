import numpy as np
import pandas as pd
import pytest

from marketrisk import allocation, attribution


def random_cov(n=8, seed=1):
    a = np.random.default_rng(seed).normal(size=(n, n))
    return a @ a.T / n + 0.1 * np.eye(n)


def test_equal_risk_contributions_and_long_only():
    cov = random_cov()
    w = allocation.risk_parity_weights(cov)
    rc = w * (cov @ w)
    assert w.sum() == pytest.approx(1.0) and (w > 0).all()
    assert np.allclose(rc, rc.mean(), rtol=1e-8)


def test_uncorrelated_assets_get_inverse_volatility_weights():
    vol = np.array([0.01, 0.02, 0.04])
    w = allocation.risk_parity_weights(np.diag(vol**2))
    assert np.allclose(w, (1 / vol) / (1 / vol).sum())


def test_two_assets_closed_form_for_any_correlation():
    s1, s2 = 0.01, 0.03
    for rho in (-0.5, 0.0, 0.9):
        cov = np.array([[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]])
        assert allocation.risk_parity_weights(cov)[0] == pytest.approx(s2 / (s1 + s2))


def test_identical_assets_get_equal_weights_and_scale_does_not_matter():
    cov = 0.0004 * (0.3 * np.ones((4, 4)) + 0.7 * np.eye(4))
    assert np.allclose(allocation.risk_parity_weights(cov), 0.25)
    cov = random_cov(5, seed=3)
    assert np.allclose(allocation.risk_parity_weights(cov), allocation.risk_parity_weights(100 * cov))


def test_bad_covariance_is_rejected():
    with pytest.raises(ValueError, match="symmetric"):
        allocation.risk_parity_weights(np.array([[1.0, 0.2], [0.0, 1.0]]))
    with pytest.raises(ValueError, match="positive definite"):
        allocation.risk_parity_weights(np.array([[1.0, 1.0], [1.0, 1.0]]))
    with pytest.raises(ValueError, match="square"):
        allocation.risk_parity_weights(np.ones((2, 3)))


@pytest.fixture
def three_assets():
    rng = np.random.default_rng(5)
    vols = np.array([0.005, 0.01, 0.02])
    data = rng.normal(size=(1200, 3)) * vols
    return pd.DataFrame(data, columns=list("ABC"), index=pd.bdate_range("2015-01-01", periods=1200))


def test_compare_allocations_shares_add_up_and_estimation_shares_are_equal(three_assets):
    ew = np.full(3, 1 / 3)
    assets, port = allocation.compare_allocations(three_assets, 600, ew)
    share_cols = [c for c in assets if c.startswith("share_of_var")]
    assert np.allclose(assets[share_cols].sum(), 100)
    assert np.allclose(assets["share_of_var_% (Risk parity, estimation)"], 100 / 3, atol=1e-6)
    # equal weight leaves the most volatile asset with most of the risk
    assert assets["share_of_var_% (Equal weight, estimation)"].idxmax() == "C"
    assert port.loc["Risk parity", "daily_vol_%"] < port.loc["Equal weight", "daily_vol_%"]


def test_weights_use_only_the_estimation_days(three_assets):
    ew = np.full(3, 1 / 3)
    base, _ = allocation.compare_allocations(three_assets, 600, ew)
    changed = three_assets.copy()
    changed.iloc[600:] *= 5.0                      # a different future
    after, _ = allocation.compare_allocations(changed, 600, ew)
    col = "weight_% (Risk parity)"
    assert np.allclose(base[col], after[col])


def test_risk_parity_shares_match_component_var(three_assets):
    ew = np.full(3, 1 / 3)
    assets, _ = allocation.compare_allocations(three_assets, 600, ew)
    w = assets["weight_% (Risk parity)"].to_numpy() / 100
    direct = attribution.component_var(three_assets.iloc[600:], w)["share_of_var_%"]
    assert np.allclose(direct, assets["share_of_var_% (Risk parity, out of sample)"])


def test_rolling_weights_use_only_past_days_and_change_every_step(three_assets):
    w = allocation.rolling_risk_parity(three_assets, 600, window=250, step=60)
    assert w.index.equals(three_assets.index[600:])
    assert np.allclose(w.sum(axis=1), 1) and (w > 0).all().all()
    first = allocation.risk_parity_weights(three_assets.iloc[350:600].cov().to_numpy())
    second = allocation.risk_parity_weights(three_assets.iloc[410:660].cov().to_numpy())
    assert np.allclose(w.iloc[:60], first) and np.allclose(w.iloc[60], second)
    changed = three_assets.copy()
    changed.iloc[660:] *= np.array([5.0, 1.0, 1.0])       # a different future
    after = allocation.rolling_risk_parity(changed, 600, window=250, step=60)
    assert np.allclose(w.iloc[:120], after.iloc[:120])
    assert not np.allclose(w.iloc[120], after.iloc[120])


def test_turnover_is_half_the_absolute_weight_change():
    w = pd.DataFrame([[0.5, 0.5]] * 2 + [[0.7, 0.3]] * 2 + [[0.6, 0.4]], columns=["A", "B"])
    assert allocation.turnover(w, step=2).tolist() == pytest.approx([0.2, 0.1])


def test_compare_rebalancing_matches_the_fixed_comparison(three_assets):
    ew = np.full(3, 1 / 3)
    port, series = allocation.compare_rebalancing(three_assets, 600, ew)
    _, fixed = allocation.compare_allocations(three_assets, 600, ew)
    for col in ("daily_vol_%", "historical_var_%", "worst_day_%", "largest_share_of_var_%"):
        assert port.loc["Equal weight", col] == pytest.approx(fixed.loc["Equal weight", col])
        assert port.loc["Risk parity (fixed)", col] == pytest.approx(fixed.loc["Risk parity", col])
    assert port["annual_one_way_turnover_%"].iloc[:2].eq(0).all()
    assert port.loc["Risk parity (rolling)", "annual_one_way_turnover_%"] > 0
    assert series.index.equals(three_assets.index)
    weights = allocation.rolling_risk_parity(three_assets, 600)
    assert np.allclose(series.iloc[600:], (three_assets.iloc[600:] * weights).sum(axis=1))


def test_rolling_weights_reject_a_window_longer_than_the_history(three_assets):
    with pytest.raises(ValueError, match="window"):
        allocation.rolling_risk_parity(three_assets, 100, window=250)


def test_min_variance_two_assets_closed_form_and_corner_solution():
    s1, s2, rho = 0.01, 0.02, 0.2
    cov = np.array([[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]])
    w1 = (s2**2 - rho * s1 * s2) / (s1**2 + s2**2 - 2 * rho * s1 * s2)
    assert allocation.min_variance_weights(cov)[0] == pytest.approx(w1, abs=1e-6)
    # rho > s1 / s2: the unconstrained solution shorts asset 2, long-only holds none of it
    cov = np.array([[s1**2, 0.9 * s1 * s2], [0.9 * s1 * s2, s2**2]])
    assert np.allclose(allocation.min_variance_weights(cov), [1.0, 0.0], atol=1e-6)


def test_min_variance_has_the_lowest_variance_of_the_three():
    cov = random_cov(6, seed=4)
    mv = allocation.min_variance_weights(cov)
    for other in (allocation.risk_parity_weights(cov), np.full(6, 1 / 6)):
        assert mv @ cov @ mv <= other @ cov @ other + 1e-12


def test_compare_min_variance_reuses_the_risk_parity_figures(three_assets):
    eq = np.full(3, 1 / 3)
    t = allocation.compare_min_variance(three_assets, 500, eq, window=100, step=50)
    ref, _ = allocation.compare_rebalancing(three_assets, 500, eq, window=100, step=50)
    for name in ("Equal weight", "Risk parity (fixed)", "Risk parity (rolling)"):
        assert t.loc[name, "daily_vol_%"] == pytest.approx(ref.loc[name, "daily_vol_%"])
        assert t.loc[name, "annual_one_way_turnover_%"] == pytest.approx(ref.loc[name, "annual_one_way_turnover_%"])


def test_traded_weights_by_hand_for_two_assets():
    returns = pd.DataFrame([[0.10, -0.10], [0.0, 0.0]], columns=["a", "b"])
    # 50/50 drifts to 55/45, so 5% of the book is traded back.
    assert allocation.traded_weights(returns, [0.5, 0.5]).tolist() == pytest.approx([0.05])


def test_no_drift_trades_when_all_assets_move_together_and_target_changes_are_counted():
    returns = pd.DataFrame(0.02, index=range(3), columns=["a", "b"])
    targets = np.array([[0.5, 0.5], [0.5, 0.5], [0.8, 0.2]])
    assert allocation.traded_weights(returns, targets).tolist() == pytest.approx([0.0, 0.3])


def test_cost_drag_is_twice_one_way_turnover_times_the_rate(three_assets):
    table = allocation.compare_costs(three_assets, 500, np.full(3, 1 / 3), cost_bps=10)
    assert np.allclose(table["annual_cost_drag_bps"], 0.2 * table["annual_one_way_turnover_%"])
    assert (table["annual_one_way_turnover_%"] > 0).all()     # even fixed weights trade every day


def test_window_sensitivity_cell_matches_a_direct_run(three_assets):
    grid = allocation.window_sensitivity(three_assets, 500, windows=(100, 250), steps=(60,))
    assert len(grid) == 4                                     # 2 allocations x 2 windows x 1 step
    w = allocation.rolling_risk_parity(three_assets, 500, 250, 60)
    port = (three_assets.iloc[500:] * w).sum(axis=1)
    assert grid.loc[("Risk parity", 250, 60), "daily_vol_%"] == pytest.approx(100 * port.std())


def test_window_sensitivity_rejects_a_window_longer_than_the_estimation_sample(three_assets):
    with pytest.raises(ValueError, match="window"):
        allocation.window_sensitivity(three_assets, 500, windows=(600,), steps=(60,))


def fat_tailed_returns(m=4000, n=4, seed=5):
    rng = np.random.default_rng(seed)
    common = rng.standard_t(4, size=(m, 1))
    return pd.DataFrame(0.01 * (0.6 * common + rng.standard_t(4, size=(m, n)) * np.arange(1, n + 1) / 2),
                        columns=[f"a{i}" for i in range(n)])


def test_tail_parity_equalises_shares_of_es():
    r = fat_tailed_returns()
    w = allocation.tail_risk_parity_weights(r, 0.05)
    share = attribution.component_es(r, w, 0.05)["share_of_es_%"]
    assert w.sum() == pytest.approx(1.0) and (w > 0).all()
    assert np.allclose(share, 25.0, atol=1.0)


def test_tail_parity_ignores_scale_and_matches_variance_parity_for_gaussian_returns():
    r = np.random.default_rng(2).multivariate_normal(
        np.zeros(3), np.diag([1.0, 4.0, 9.0]) * 1e-4, size=40_000)
    w = allocation.tail_risk_parity_weights(r, 0.05)
    assert np.allclose(w, allocation.tail_risk_parity_weights(10 * r, 0.05))
    assert np.allclose(w, allocation.risk_parity_weights(np.cov(r.T)), atol=0.01)


def test_tail_parity_gives_less_weight_to_the_asset_with_crashes():
    rng = np.random.default_rng(3)
    r = rng.normal(0, 0.01, size=(5000, 2))
    r[:, 1] -= np.where(rng.random(5000) < 0.02, 0.05, 0.0)
    es_w = allocation.tail_risk_parity_weights(r, 0.025)
    assert es_w[1] < allocation.risk_parity_weights(np.cov(r.T))[1] < 0.5


def test_tail_parity_rejects_a_tail_that_is_too_short():
    with pytest.raises(ValueError):
        allocation.tail_risk_parity_weights(np.zeros((100, 4)), 0.025)


def test_tail_parity_table_uses_only_estimation_days_for_weights():
    r = fat_tailed_returns(m=1500)
    changed = r.copy()
    changed.iloc[1000:] *= 3
    a = allocation.compare_tail_parity(r, 1000, np.full(4, 0.25), es_alpha=0.05)
    b = allocation.compare_tail_parity(changed, 1000, np.full(4, 0.25), es_alpha=0.05)
    pd.testing.assert_frame_equal(a.filter(like="weight_%", axis=0), b.filter(like="weight_%", axis=0))


def test_bootstrap_parity_weights_is_reproducible_and_well_formed():
    r = fat_tailed_returns(m=1000)
    a = allocation.bootstrap_parity_weights(r, 0.05, n_boot=30, seed=1)
    b = allocation.bootstrap_parity_weights(r, 0.05, n_boot=30, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert list(a.index) == list(r.columns)
    for label in ("variance parity", "ES parity"):
        assert a[f"{label}: weight_%"].sum() == pytest.approx(100.0)
        assert (a[f"{label}: p5_%"] <= a[f"{label}: p95_%"]).all()
        assert (a[f"{label}: sd_%"] > 0).all()


def test_bootstrap_shows_tail_weights_are_noisier_than_variance_weights():
    r = fat_tailed_returns(m=1000)
    out = allocation.bootstrap_parity_weights(r, 0.025, n_boot=60, seed=2)
    assert out["ES parity: sd_%"].mean() > out["variance parity: sd_%"].mean()


def test_resample_days_iid_matches_plain_draw_and_blocks_are_runs():
    m = 50
    a = allocation.resample_days(np.random.default_rng(3), m, 1)
    assert (a == np.random.default_rng(3).integers(0, m, size=m)).all()
    idx = allocation.resample_days(np.random.default_rng(4), m, 10)
    assert len(idx) == m and idx.min() >= 0 and idx.max() < m
    # inside each block consecutive days follow each other (wrapping at the end)
    for k in range(0, m, 10):
        assert ((np.diff(idx[k:k + 10]) % m) == 1).all()
    # a length that is not a multiple of the block is cut to m
    assert len(allocation.resample_days(np.random.default_rng(5), 47, 10)) == 47


def test_block_bootstrap_is_reproducible_and_keeps_weights_well_formed():
    r = fat_tailed_returns(m=1000)
    a = allocation.bootstrap_parity_weights(r, 0.05, n_boot=20, seed=1, block=20)
    b = allocation.bootstrap_parity_weights(r, 0.05, n_boot=20, seed=1, block=20)
    pd.testing.assert_frame_equal(a, b)
    assert a["variance parity: weight_%"].sum() == pytest.approx(100.0)
    assert (a["ES parity: sd_%"] > 0).all()


def test_bootstrap_oos_es_is_reproducible_and_brackets_the_point_estimate():
    r = fat_tailed_returns(m=3000)
    a = allocation.bootstrap_oos_es(r, 1000, np.full(4, 0.25), 0.05, n_boot=100, block=10, seed=3)
    b = allocation.bootstrap_oos_es(r, 1000, np.full(4, 0.25), 0.05, n_boot=100, block=10, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 6
    assert ((a["p5_%"] <= a["p95_%"])).all()
    levels = a.iloc[:3]
    assert ((levels["p5_%"] <= levels["historical_es_%"]) & (levels["historical_es_%"] <= levels["p95_%"])).all()


def test_bootstrap_oos_es_point_estimate_matches_direct_calculation():
    r = fat_tailed_returns(m=3000)
    w = np.full(4, 0.25)
    out = allocation.bootstrap_oos_es(r, 1000, w, 0.05, n_boot=20, block=10)
    port = r.iloc[1000:] @ w
    direct = -100 * port[port <= port.quantile(0.05)].mean()
    assert out.loc["Equal weight", "historical_es_%"] == pytest.approx(direct)
    diff = out.loc["Risk parity (ES) minus Equal weight", "historical_es_%"]
    assert diff == pytest.approx(out.loc["Risk parity (ES)", "historical_es_%"] - direct)

