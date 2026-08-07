"""Tests for the phase 2 P&L construction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.returns import (
    asset_returns,
    build_pnl,
    drawdown_series,
    drifting_weight_returns,
    fixed_weight_returns,
    sleeve_returns,
    tail_comparison,
)


@pytest.fixture
def two_asset_returns() -> pd.DataFrame:
    dates = pd.bdate_range("2020-01-01", periods=4)
    return pd.DataFrame(
        {"AAA": [0.10, -0.05, 0.02, 0.00], "BBB": [0.00, 0.05, -0.02, 0.01]},
        index=dates,
    )


def test_asset_returns_are_simple_not_log():
    dates = pd.bdate_range("2020-01-01", periods=3)
    prices = pd.DataFrame({"AAA": [100.0, 110.0, 99.0]}, index=dates)

    result = asset_returns(prices)

    assert len(result) == 2
    assert result.iloc[0, 0] == pytest.approx(0.10)
    assert result.iloc[1, 0] == pytest.approx(-0.10)


def test_fixed_weight_returns_is_weighted_sum(two_asset_returns):
    result = fixed_weight_returns(two_asset_returns, {"AAA": 0.6, "BBB": 0.4})

    expected = 0.6 * two_asset_returns["AAA"] + 0.4 * two_asset_returns["BBB"]
    pd.testing.assert_series_equal(result, expected.rename("portfolio_return"))


def test_weights_must_sum_to_one(two_asset_returns):
    with pytest.raises(ValueError, match="sum to 1.0"):
        fixed_weight_returns(two_asset_returns, {"AAA": 0.6, "BBB": 0.3})


def test_missing_weight_raises(two_asset_returns):
    with pytest.raises(KeyError, match="BBB"):
        fixed_weight_returns(two_asset_returns, {"AAA": 1.0})


def test_drifting_and_fixed_agree_on_first_day(two_asset_returns):
    weights = {"AAA": 0.6, "BBB": 0.4}
    fixed = fixed_weight_returns(two_asset_returns, weights)
    drifting = drifting_weight_returns(two_asset_returns, weights)

    # Before any drift can accumulate the two conventions are identical.
    assert drifting.iloc[0] == pytest.approx(fixed.iloc[0])


def test_drifting_weights_compound_to_buy_and_hold(two_asset_returns):
    weights = {"AAA": 0.6, "BBB": 0.4}
    drifting = drifting_weight_returns(two_asset_returns, weights)

    growth = (1.0 + two_asset_returns).cumprod().iloc[-1]
    expected_terminal = 0.6 * growth["AAA"] + 0.4 * growth["BBB"]
    assert float((1.0 + drifting).prod()) == pytest.approx(expected_terminal)


def test_sleeve_returns_sum_to_portfolio_return(two_asset_returns):
    weights = {"AAA": 0.6, "BBB": 0.4}
    sleeves = {"AAA": "equity", "BBB": "rates"}

    contributions = sleeve_returns(two_asset_returns, weights, sleeves)
    portfolio = fixed_weight_returns(two_asset_returns, weights)

    assert list(contributions.columns) == ["equity", "rates"]
    np.testing.assert_allclose(contributions.sum(axis=1).to_numpy(), portfolio.to_numpy())


def test_build_pnl_scales_by_notional(two_asset_returns):
    portfolio = fixed_weight_returns(two_asset_returns, {"AAA": 0.5, "BBB": 0.5})

    pnl = build_pnl(portfolio, 1_000_000.0)

    assert pnl.name == "pnl"
    np.testing.assert_allclose(pnl.to_numpy(), portfolio.to_numpy() * 1_000_000.0)


def test_drawdown_is_zero_at_new_highs():
    dates = pd.bdate_range("2020-01-01", periods=4)
    series = pd.Series([0.10, -0.50, 0.00, 2.00], index=dates)

    drawdown = drawdown_series(series)

    assert drawdown.iloc[0] == pytest.approx(0.0)
    assert drawdown.iloc[1] == pytest.approx(-0.50)
    assert drawdown.max() <= 0.0


def test_tail_comparison_recovers_normal_quantiles_on_normal_data():
    rng = np.random.default_rng(0)
    series = pd.Series(rng.standard_normal(200_000))

    table = tail_comparison(series).set_index("confidence")

    # On genuinely normal data the empirical and normal quantiles must coincide.
    assert table.loc[0.99, "empirical_over_normal"] == pytest.approx(1.0, abs=0.02)
    assert table.loc[0.99, "empirical_exceedance_rate"] == pytest.approx(0.01, abs=0.002)
