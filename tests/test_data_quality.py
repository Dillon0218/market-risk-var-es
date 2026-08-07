"""Tests for the phase 1 data layer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.download import _extract_field, _max_run, align_panel, quality_report


@pytest.fixture
def sample_prices() -> pd.DataFrame:
    dates = pd.bdate_range("2020-01-01", periods=10)
    return pd.DataFrame(
        {
            "AAA": [100.0, 101, 102, 103, 104, 105, 106, 107, 108, 109],
            # BBB lists late (first two days NaN) and then goes stale for 4 days.
            "BBB": [np.nan, np.nan, 50.0, 50, 50, 50, 50, 51, 52, 53],
        },
        index=dates,
    )


def test_max_run_counts_longest_true_streak():
    assert _max_run(pd.Series([False, True, True, False, True])) == 2
    assert _max_run(pd.Series([], dtype=bool)) == 0
    assert _max_run(pd.Series([True, True, True])) == 3


def test_quality_report_reports_listing_date_not_gaps(sample_prices):
    report = quality_report(sample_prices, {"max_consecutive_stale_days": 3}).set_index("ticker")

    # A late inception must show up as a later start date, not as missing days.
    assert report.loc["BBB", "start"] == "2020-01-03"
    assert report.loc["BBB", "n_missing_in_life"] == 0
    assert report.loc["AAA", "n_obs"] == 10


def test_quality_report_flags_stale_prices(sample_prices):
    report = quality_report(sample_prices, {"max_consecutive_stale_days": 3}).set_index("ticker")

    # BBB is unchanged on 4 consecutive days; AAA never repeats a price.
    assert report.loc["BBB", "max_consecutive_stale"] == 4
    assert bool(report.loc["BBB", "stale_flag"]) is True
    assert bool(report.loc["AAA", "stale_flag"]) is False


def test_quality_report_counts_extreme_moves():
    dates = pd.bdate_range("2020-01-01", periods=4)
    prices = pd.DataFrame({"AAA": [100.0, 100, 70, 100]}, index=dates)

    report = quality_report(prices, {"extreme_move_threshold": 0.20}).set_index("ticker")

    assert report.loc["AAA", "n_extreme_moves"] == 2
    assert report.loc["AAA", "worst_day_log_return"] == pytest.approx(np.log(0.7), abs=1e-5)


def test_align_panel_drops_incomplete_rows(sample_prices):
    panel = align_panel(sample_prices, "2020-01-01", None)

    # The two days before BBB lists cannot support a fixed-weight portfolio return.
    assert len(panel) == 8
    assert panel.index[0] == pd.Timestamp("2020-01-03")
    assert not panel.isna().any().any()


def test_align_panel_respects_end_date(sample_prices):
    panel = align_panel(sample_prices, "2020-01-03", "2020-01-08")
    assert panel.index[-1] <= pd.Timestamp("2020-01-08")


def test_extract_field_handles_multiindex_response():
    dates = pd.bdate_range("2020-01-01", periods=3)
    columns = pd.MultiIndex.from_product([["Close", "Volume"], ["AAA", "BBB"]])
    raw = pd.DataFrame(np.arange(12, dtype=float).reshape(3, 4), index=dates, columns=columns)

    frame = _extract_field(raw, ["AAA", "BBB"], "close")

    assert list(frame.columns) == ["AAA", "BBB"]
    assert len(frame) == 3


def test_extract_field_raises_on_unknown_field():
    dates = pd.bdate_range("2020-01-01", periods=3)
    raw = pd.DataFrame({"Open": [1.0, 2, 3]}, index=dates)

    with pytest.raises(KeyError):
        _extract_field(raw, ["AAA"], "close")
