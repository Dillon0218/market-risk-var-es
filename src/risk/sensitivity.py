"""Hyperparameter sensitivity and stressed VaR.

**Why this exists.** Phase 4 asks "is this model correct?". This module asks the
question a model validator actually has to answer: *how much of the reported
number is a choice rather than a measurement?*

Every model in the suite carries hyperparameters that no theory pins down - a
250-day window, a decay of 0.94 - and which are usually inherited from a vendor
default. If moving them inside their defensible range swings the exceedance rate
from passing to failing, then the original pass was luck, and the honest output
is a range rather than a point estimate. That gap is model risk, and it is
reported here as an explicit number.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.backtest.coverage import basel_zone, exceedances, kupiec_pof
from src.models.base import _tag
from src.models.historical import AgeWeightedHistoricalSimulation, HistoricalSimulation
from src.models.montecarlo import MonteCarloMultivariate
from src.models.parametric import EWMANormal


def sensitivity_grid(
    portfolio_returns: pd.Series,
    asset_returns: pd.DataFrame,
    weights: dict[str, float],
    grid: dict[str, list],
    levels: Sequence[float] = (0.99,),
) -> pd.DataFrame:
    """Backtest one model family across a grid of its hyperparameter.

    Each row is one hyperparameter setting; the spread across rows within a
    family is the quantity of interest.
    """
    rows: list[dict[str, Any]] = []

    for window in grid.get("hs_windows", []):
        rows.extend(
            _evaluate(HistoricalSimulation(window=window), "Historical simulation", "window",
                      window, portfolio_returns, asset_returns, levels)
        )
    for lam in grid.get("ewma_lambdas", []):
        rows.extend(
            _evaluate(EWMANormal(lam=lam), "EWMA", "lambda",
                      lam, portfolio_returns, asset_returns, levels)
        )
    for decay in grid.get("awhs_decays", []):
        rows.extend(
            _evaluate(AgeWeightedHistoricalSimulation(window=500, decay=decay),
                      "Age-weighted HS", "decay", decay, portfolio_returns, asset_returns, levels)
        )
    for df in grid.get("mc_dfs", []):
        rows.extend(
            _evaluate(MonteCarloMultivariate(weights=weights, df=df), "Monte Carlo", "t df",
                      df, portfolio_returns, asset_returns, levels)
        )

    return pd.DataFrame(rows)


def _evaluate(
    model,
    family: str,
    parameter_name: str,
    parameter_value: Any,
    portfolio_returns: pd.Series,
    asset_returns: pd.DataFrame,
    levels: Sequence[float],
) -> list[dict[str, Any]]:
    forecasts = model.run(portfolio_returns, asset_returns, levels)
    actual = portfolio_returns.reindex(forecasts.index)

    rows = []
    for level in levels:
        tag = _tag(level)
        var = forecasts[f"var_{tag}"]
        hits = exceedances(actual, var)
        pof = kupiec_pof(hits, level)

        rows.append(
            {
                "family": family,
                "parameter": parameter_name,
                "value": parameter_value,
                "model": model.name,
                "level": level,
                "n": pof["n"],
                "n_exceedances": pof["n_exceedances"],
                "observed_rate": pof["observed_rate"],
                "kupiec_p": pof["kupiec_p"],
                "passes_kupiec": pof["kupiec_p"] > 0.05,
                "mean_var": float(var.mean()),
                "mean_es": float(forecasts[f"es_{tag}"].mean()),
            }
        )
    return rows


def summarise_sensitivity(grid_results: pd.DataFrame, level: float = 0.99) -> pd.DataFrame:
    """Collapse the grid into one model-risk range per family.

    ``rate_spread_bp`` is the headline: how many basis points of exceedance rate
    are attributable purely to the hyperparameter choice. ``verdict_flips``
    records whether the pass/fail conclusion itself changes - the outcome a
    validator cares about most, because it means the model's approval was a
    function of an arbitrary setting.
    """
    subset = grid_results.loc[grid_results["level"] == level]
    rows = []

    for family, block in subset.groupby("family", sort=False):
        rates = block["observed_rate"]
        passes = block["passes_kupiec"]
        rows.append(
            {
                "family": family,
                "parameter": block["parameter"].iloc[0],
                "settings_tested": len(block),
                "range_tested": f"{block['value'].min()} - {block['value'].max()}",
                "min_rate": float(rates.min()),
                "max_rate": float(rates.max()),
                "rate_spread_bp": float((rates.max() - rates.min()) * 10_000),
                "min_mean_var": float(block["mean_var"].min()),
                "max_mean_var": float(block["mean_var"].max()),
                "var_level_spread_pct": float(
                    (block["mean_var"].max() - block["mean_var"].min()) / block["mean_var"].min()
                ),
                "n_passing": int(passes.sum()),
                "verdict_flips": bool(passes.any() and not passes.all()),
            }
        )
    return pd.DataFrame(rows)


def stressed_var(
    portfolio_returns: pd.Series,
    level: float = 0.99,
    window: int = 250,
) -> dict[str, Any]:
    """Basel 2.5 stressed VaR: the model calibrated on its worst 250-day window.

    Ordinary VaR is procyclical - it falls in calm markets precisely because
    markets are calm, so capital is lightest just before it is needed. Stressed
    VaR removes the procyclicality by fixing the calibration window to the worst
    period in the record, and the ratio of the two is a direct measure of how
    much a current-conditions number can understate a crisis.
    """
    rolling_vol = portfolio_returns.rolling(window).std(ddof=1)
    worst_end = rolling_vol.idxmax()
    end_position = portfolio_returns.index.get_loc(worst_end)
    stress_window = portfolio_returns.iloc[end_position - window + 1 : end_position + 1]

    stress_quantile = float(np.quantile(stress_window, 1.0 - level))
    stress_tail = stress_window[stress_window <= stress_quantile]

    recent_window = portfolio_returns.iloc[-window:]
    recent_quantile = float(np.quantile(recent_window, 1.0 - level))
    recent_tail = recent_window[recent_window <= recent_quantile]

    stressed = -stress_quantile
    current = -recent_quantile
    return {
        "level": level,
        "stress_window_start": stress_window.index[0].date().isoformat(),
        "stress_window_end": stress_window.index[-1].date().isoformat(),
        "stress_window_ann_vol": float(stress_window.std(ddof=1) * np.sqrt(252)),
        "stressed_var": stressed,
        "stressed_es": -float(stress_tail.mean()),
        "current_var": current,
        "current_es": -float(recent_tail.mean()),
        "current_window_ann_vol": float(recent_window.std(ddof=1) * np.sqrt(252)),
        "stressed_over_current": stressed / current if current > 0 else np.nan,
        "basel_combined_var": stressed + current,
    }


def procyclicality(
    var_series: pd.Series,
    window: int = 250,
) -> dict[str, float]:
    """How far a model's VaR falls in calm markets relative to its own peak.

    A large ``trough_to_peak`` ratio means the model is heavily procyclical: it
    releases capital in quiet periods, which is exactly when a regime shift is
    least priced.
    """
    smoothed = var_series.rolling(window).mean().dropna()
    if smoothed.empty:
        return {"var_peak": np.nan, "var_trough": np.nan, "trough_to_peak": np.nan}

    peak = float(smoothed.max())
    trough = float(smoothed.min())
    return {
        "var_peak": peak,
        "var_trough": trough,
        "trough_to_peak": trough / peak if peak > 0 else np.nan,
        "peak_date": smoothed.idxmax().date().isoformat(),
        "trough_date": smoothed.idxmin().date().isoformat(),
    }
