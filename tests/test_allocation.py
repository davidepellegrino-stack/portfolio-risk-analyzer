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
