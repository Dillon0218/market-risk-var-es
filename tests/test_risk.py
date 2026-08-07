"""Tests for the risk decomposition and sensitivity layer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.risk.decomposition import component_es, component_var, incremental_var
from src.risk.sensitivity import procyclicality, stressed_var, summarise_sensitivity


@pytest.fixture
def toy_book() -> tuple[pd.DataFrame, pd.Series, dict[str, float], dict[str, str]]:
    rng = np.random.default_rng(11)
    n = 2000
    index = pd.bdate_range("2010-01-01", periods=n)

    equity = rng.standard_normal(n) * 0.012
    # Bonds are negatively correlated with equity, so they should show up as a
    # tail-risk hedge in the decomposition.
    bond = -0.4 * equity + rng.standard_normal(n) * 0.004
    assets = pd.DataFrame({"EQ": equity, "BD": bond}, index=index)

    # 80/20 rather than 60/40: at 60/40 this book sits almost exactly on its
    # minimum-variance point, where dropping *either* sleeve raises portfolio
    # vol and the incremental-risk signs stop being informative.
    weights = {"EQ": 0.8, "BD": 0.2}
    sleeves = {"EQ": "equity", "BD": "rates"}
    portfolio = pd.Series(assets.to_numpy() @ np.array([0.8, 0.2]), index=index)
    return assets, portfolio, weights, sleeves


def test_component_es_sums_exactly_to_portfolio_es(toy_book):
    assets, portfolio, weights, _ = toy_book

    components = component_es(assets, portfolio, weights, level=0.99)

    # Euler allocation of ES is exact - this is the defining property.
    threshold = np.quantile(portfolio, 0.01)
    portfolio_es = -portfolio[portfolio <= threshold].mean()
    assert components["component_es"].sum() == pytest.approx(portfolio_es)
    assert components["contribution_share"].sum() == pytest.approx(1.0)


def test_component_es_identifies_a_hedge_as_negative(toy_book):
    assets, portfolio, weights, _ = toy_book

    components = component_es(assets, portfolio, weights, level=0.99)

    # The negatively-correlated sleeve gains when the book is in its tail.
    assert components.loc["BD", "component_es"] < 0
    assert components.loc["EQ", "component_es"] > 0


def test_component_var_sums_approximately_to_portfolio_var(toy_book):
    assets, portfolio, weights, _ = toy_book

    components = component_var(assets, portfolio, weights, level=0.99)

    # Only approximate for VaR - but it should be in the right neighbourhood.
    assert 0.7 < components.attrs["sum_check"] < 1.3
    assert components.attrs["n_neighbourhood"] >= 5


def test_incremental_var_shows_a_hedge_reduces_risk_when_removed(toy_book):
    assets, _, weights, sleeves = toy_book

    incremental = incremental_var(assets, weights, sleeves, level=0.99).set_index("sleeve")

    # Dropping the hedge should make the book riskier, i.e. negative increment.
    assert incremental.loc["rates", "incremental_var"] < 0
    assert incremental.loc["equity", "incremental_var"] > 0


def test_stressed_var_picks_the_highest_volatility_window():
    index = pd.bdate_range("2010-01-01", periods=1200)
    rng = np.random.default_rng(3)
    values = rng.standard_normal(1200) * 0.005
    # Inject a clearly identifiable high-volatility stretch.
    values[400:650] = rng.standard_normal(250) * 0.04
    series = pd.Series(values, index=index)

    result = stressed_var(series, level=0.99, window=250)

    assert pd.Timestamp(result["stress_window_end"]) >= index[600]
    assert pd.Timestamp(result["stress_window_end"]) <= index[700]
    assert result["stressed_var"] > result["current_var"]
    assert result["stressed_over_current"] > 1.0


def test_procyclicality_trough_is_below_peak():
    index = pd.bdate_range("2010-01-01", periods=1000)
    # A VaR path that spikes and then decays back down.
    values = np.concatenate([np.full(400, 0.01), np.full(200, 0.04), np.full(400, 0.01)])
    result = procyclicality(pd.Series(values, index=index), window=250)

    assert result["var_trough"] < result["var_peak"]
    assert 0.0 < result["trough_to_peak"] < 1.0


def test_summarise_sensitivity_detects_a_verdict_flip():
    grid = pd.DataFrame(
        {
            "family": ["HS", "HS", "HS"],
            "parameter": ["window"] * 3,
            "value": [125, 250, 500],
            "level": [0.99] * 3,
            "observed_rate": [0.02, 0.015, 0.010],
            "passes_kupiec": [False, False, True],
            "mean_var": [0.013, 0.0149, 0.0152],
            "mean_es": [0.018, 0.019, 0.020],
        }
    )

    summary = summarise_sensitivity(grid, level=0.99).iloc[0]

    assert bool(summary["verdict_flips"])
    assert summary["rate_spread_bp"] == pytest.approx(100.0)
    assert summary["n_passing"] == 1


def test_summarise_sensitivity_no_flip_when_all_agree():
    grid = pd.DataFrame(
        {
            "family": ["EWMA"] * 2,
            "parameter": ["lambda"] * 2,
            "value": [0.94, 0.97],
            "level": [0.99] * 2,
            "observed_rate": [0.018, 0.017],
            "passes_kupiec": [False, False],
            "mean_var": [0.012, 0.0124],
            "mean_es": [0.015, 0.016],
        }
    )

    summary = summarise_sensitivity(grid, level=0.99).iloc[0]

    assert not bool(summary["verdict_flips"])
    assert summary["n_passing"] == 0
