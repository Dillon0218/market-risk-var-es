"""Tests for the backtesting layer.

Where possible the expected values are derived analytically rather than from a
previous run of this code, so the tests check the statistics themselves and not
merely that behaviour is unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.backtest.coverage import (
    basel_multiplier,
    basel_traffic_light,
    basel_zone,
    christoffersen_conditional_coverage,
    christoffersen_independence,
    exceedance_severity,
    exceedances,
    kupiec_pof,
)
from src.backtest.es_tests import acerbi_szekely_z1, acerbi_szekely_z2


def _hits(pattern: list[int]) -> pd.Series:
    index = pd.bdate_range("2010-01-01", periods=len(pattern))
    return pd.Series(np.array(pattern, dtype=bool), index=index)


def test_exceedance_flags_losses_worse_than_var():
    index = pd.bdate_range("2010-01-01", periods=4)
    actual = pd.Series([-0.03, -0.01, 0.02, -0.0201], index=index)
    var = pd.Series([0.02, 0.02, 0.02, 0.02], index=index)

    result = exceedances(actual, var)

    # Breach requires the loss to be strictly worse than VaR.
    assert list(result) == [True, False, False, True]


def test_kupiec_is_near_zero_at_exactly_expected_rate():
    # 10 exceedances in 1000 days is exactly the 99% expectation.
    result = kupiec_pof(_hits([1] * 10 + [0] * 990), level=0.99)

    assert result["n_exceedances"] == 10
    assert result["observed_rate"] == pytest.approx(0.01)
    assert result["kupiec_lr"] == pytest.approx(0.0, abs=1e-9)
    assert result["kupiec_p"] == pytest.approx(1.0)


def test_kupiec_matches_analytic_likelihood_ratio():
    n, x, p = 1000, 20, 0.01
    result = kupiec_pof(_hits([1] * x + [0] * (n - x)), level=0.99)

    pi_hat = x / n
    expected_lr = -2.0 * (
        x * np.log(p) + (n - x) * np.log(1 - p)
        - x * np.log(pi_hat) - (n - x) * np.log(1 - pi_hat)
    )
    assert result["kupiec_lr"] == pytest.approx(expected_lr)
    assert result["kupiec_p"] == pytest.approx(1 - stats.chi2.cdf(expected_lr, 1))


def test_kupiec_rejects_a_badly_undercovering_model():
    # 2% observed against a 1% target over 1000 days should be rejected.
    result = kupiec_pof(_hits([1] * 20 + [0] * 980), level=0.99)
    assert result["kupiec_p"] < 0.05


def test_kupiec_handles_zero_exceedances():
    result = kupiec_pof(_hits([0] * 500), level=0.99)

    assert result["n_exceedances"] == 0
    assert np.isfinite(result["kupiec_lr"])


def test_independence_does_not_reject_spread_out_exceedances():
    # One exceedance every 25 days: correct count, no clustering.
    pattern = ([1] + [0] * 24) * 40
    result = christoffersen_independence(_hits(pattern))

    assert result["christoffersen_ind_p"] > 0.05


def test_independence_rejects_clustered_exceedances():
    # Same number of exceedances as the test above, all in one block.
    pattern = [0] * 480 + [1] * 40 + [0] * 480
    result = christoffersen_independence(_hits(pattern))

    assert result["christoffersen_ind_p"] < 0.01
    # Probability of a breach is far higher right after a breach.
    assert result["p11"] > result["p10"]


def test_independence_matches_analytic_value():
    pattern = [0, 1, 1, 0, 0, 1, 0, 0, 0, 1]
    result = christoffersen_independence(_hits(pattern))

    # The 9 consecutive pairs are 00:3, 01:3, 10:2, 11:1.
    n00, n01, n10, n11 = 3, 3, 2, 1
    p01 = n01 / (n00 + n01)
    p11 = n11 / (n10 + n11)
    pooled = (n01 + n11) / (n00 + n01 + n10 + n11)
    expected = -2.0 * (
        (n01 + n11) * np.log(pooled) + (n00 + n10) * np.log(1 - pooled)
        - n01 * np.log(p01) - n00 * np.log(1 - p01)
        - n11 * np.log(p11) - n10 * np.log(1 - p11)
    )
    assert result["christoffersen_ind_lr"] == pytest.approx(expected)


def test_conditional_coverage_is_the_sum_of_its_parts():
    pattern = [0] * 480 + [1] * 40 + [0] * 480
    hits = _hits(pattern)

    combined = christoffersen_conditional_coverage(hits, level=0.99)

    assert combined["christoffersen_cc_lr"] == pytest.approx(
        combined["kupiec_lr"] + combined["christoffersen_ind_lr"]
    )
    assert combined["christoffersen_cc_p"] == pytest.approx(
        1 - stats.chi2.cdf(combined["christoffersen_cc_lr"], 2)
    )


@pytest.mark.parametrize(
    "count,zone,multiplier",
    [(0, "green", 3.00), (4, "green", 3.00), (5, "yellow", 3.40),
     (9, "yellow", 3.85), (10, "red", 4.00), (25, "red", 4.00)],
)
def test_basel_zones_match_the_published_table(count, zone, multiplier):
    assert basel_zone(count) == zone
    assert basel_multiplier(count) == pytest.approx(multiplier)


def test_basel_traffic_light_flags_a_red_window():
    # 20 breaches inside a single 250-day stretch forces a red window.
    pattern = [0] * 300 + [1] * 20 + [0] * 300
    result = basel_traffic_light(_hits(pattern), window=250)

    assert result["basel_red_share"] > 0.0
    assert result["basel_worst_zone"] == "red"
    assert result["basel_max_250d_exceedances"] >= 10


def test_basel_traffic_light_stays_green_for_a_good_model():
    pattern = ([1] + [0] * 99) * 10
    result = basel_traffic_light(_hits(pattern), window=250)

    assert result["basel_green_share"] == pytest.approx(1.0)
    assert result["basel_mean_multiplier"] == pytest.approx(3.00)


def test_es_z1_is_zero_when_breach_losses_equal_predicted_es():
    index = pd.bdate_range("2010-01-01", periods=5)
    var = pd.Series(0.02, index=index)
    es = pd.Series(0.03, index=index)
    # Two breaches, each losing exactly the predicted ES of 3%.
    actual = pd.Series([-0.03, 0.01, -0.03, 0.005, 0.002], index=index)

    result = acerbi_szekely_z1(actual, var, es, n_bootstrap=500)

    assert result["es_z1_n_breaches"] == 2
    assert result["es_z1"] == pytest.approx(0.0)
    assert result["es_realised_over_predicted"] == pytest.approx(1.0)


def test_es_z1_is_positive_when_the_model_understates_the_tail():
    index = pd.bdate_range("2010-01-01", periods=4)
    var = pd.Series(0.02, index=index)
    es = pd.Series(0.03, index=index)
    actual = pd.Series([-0.06, -0.06, 0.01, 0.01], index=index)

    result = acerbi_szekely_z1(actual, var, es, n_bootstrap=2000)

    assert result["es_z1"] == pytest.approx(1.0)  # realised loss is 2x the predicted ES


def test_es_z2_penalises_too_many_breaches():
    index = pd.bdate_range("2010-01-01", periods=100)
    var = pd.Series(0.02, index=index)
    es = pd.Series(0.03, index=index)

    # Exactly one breach in 100 days at the 99% level, of exactly the right size.
    good = pd.Series([0.01] * 100, index=index)
    good.iloc[0] = -0.03
    assert acerbi_szekely_z2(good, var, es, level=0.99)["es_z2"] == pytest.approx(0.0)

    # Five right-sized breaches is five times the expected tail mass.
    bad = pd.Series([0.01] * 100, index=index)
    bad.iloc[:5] = -0.03
    assert acerbi_szekely_z2(bad, var, es, level=0.99)["es_z2"] == pytest.approx(4.0)


def test_exceedance_severity_reports_breach_multiples():
    index = pd.bdate_range("2010-01-01", periods=3)
    actual = pd.Series([-0.04, -0.01, -0.06], index=index)
    var = pd.Series([0.02, 0.02, 0.02], index=index)
    hits = exceedances(actual, var)

    result = exceedance_severity(actual, var, hits)

    assert result["mean_breach_ratio"] == pytest.approx(2.5)   # (2x + 3x) / 2
    assert result["max_breach_ratio"] == pytest.approx(3.0)
    assert result["worst_breach_loss"] == pytest.approx(0.06)


def test_severity_is_nan_when_nothing_breaches():
    index = pd.bdate_range("2010-01-01", periods=3)
    actual = pd.Series([0.01, 0.01, 0.01], index=index)
    var = pd.Series([0.02, 0.02, 0.02], index=index)

    result = exceedance_severity(actual, var, exceedances(actual, var))

    assert np.isnan(result["mean_breach_ratio"])
    assert result["total_breach_loss"] == 0.0
