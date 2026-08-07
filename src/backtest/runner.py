"""Assembles the full backtest: every model, every level, every regime."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.backtest.coverage import (
    basel_traffic_light,
    christoffersen_conditional_coverage,
    exceedance_severity,
    exceedances,
)
from src.backtest.es_tests import es_summary
from src.models.base import _tag


def backtest_one(
    actual: pd.Series,
    var: pd.Series,
    es: pd.Series,
    level: float,
    run_basel: bool = True,
) -> dict[str, Any]:
    """Every diagnostic for one model at one confidence level."""
    hits = exceedances(actual, var)

    result: dict[str, Any] = {"level": level}
    result.update(christoffersen_conditional_coverage(hits, level))
    result.update(exceedance_severity(actual, var, hits))
    result.update(es_summary(actual, var, es, level))
    result["mean_var"] = float(var.mean())
    result["max_var"] = float(var.max())

    if run_basel and level >= 0.99:
        result.update(basel_traffic_light(hits))
    return result


def backtest_suite(
    actual: pd.Series,
    forecasts: pd.DataFrame,
    levels: Sequence[float],
    model_keys: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Backtest every model in a MultiIndex forecast frame.

    ``forecasts`` has columns ``(model_key, measure)`` as produced by phase 3.
    All models are evaluated on their common date range so the comparison is not
    confounded by different sample periods.
    """
    keys = list(model_keys) if model_keys is not None else list(forecasts.columns.levels[0])
    common = forecasts.dropna(how="any").index.intersection(actual.index)

    rows = []
    for key in keys:
        block = forecasts[key].loc[common]
        for level in levels:
            tag = _tag(level)
            row = backtest_one(
                actual.loc[common],
                block[f"var_{tag}"],
                block[f"es_{tag}"],
                level,
            )
            row["model"] = key
            rows.append(row)

    frame = pd.DataFrame(rows)
    ordered = ["model", "level", "n", "n_exceedances", "expected_exceedances",
               "observed_rate", "expected_rate"]
    remaining = [column for column in frame.columns if column not in ordered]
    return frame[ordered + remaining]


def backtest_by_regime(
    actual: pd.Series,
    forecasts: pd.DataFrame,
    levels: Sequence[float],
    regimes: list[dict[str, Any]],
    model_keys: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Backtest every model inside each named regime window."""
    keys = list(model_keys) if model_keys is not None else list(forecasts.columns.levels[0])
    common = forecasts.dropna(how="any").index.intersection(actual.index)

    rows = []
    for regime in regimes:
        start = pd.Timestamp(regime["start"])
        end = pd.Timestamp(regime["end"]) if regime.get("end") else common.max()
        window = common[(common >= start) & (common <= end)]
        if len(window) < 20:
            continue

        for key in keys:
            block = forecasts[key].loc[window]
            for level in levels:
                tag = _tag(level)
                row = backtest_one(
                    actual.loc[window],
                    block[f"var_{tag}"],
                    block[f"es_{tag}"],
                    level,
                    run_basel=False,
                )
                row.update(
                    {
                        "model": key,
                        "regime": regime["name"],
                        "regime_type": regime.get("type", "-"),
                        "regime_start": window.min().date().isoformat(),
                        "regime_end": window.max().date().isoformat(),
                    }
                )
                rows.append(row)

    frame = pd.DataFrame(rows)
    ordered = ["regime", "regime_type", "model", "level", "n", "n_exceedances",
               "expected_exceedances", "observed_rate"]
    remaining = [column for column in frame.columns if column not in ordered]
    return frame[ordered + remaining]


def rank_models(results: pd.DataFrame, level: float) -> pd.DataFrame:
    """Rank models at one level on the tests that decide deployability.

    The ranking is deliberately lexicographic rather than a weighted score:
    a model that fails conditional coverage is not deployable at any level of
    capital efficiency, so it cannot be rescued by scoring well elsewhere.
    Among models that pass, the tie-break is efficiency - the one holding the
    least capital for the same statistical adequacy.
    """
    subset = results.loc[results["level"] == level].copy()

    subset["passes_kupiec"] = subset["kupiec_p"] > 0.05
    subset["passes_independence"] = subset["christoffersen_ind_p"] > 0.05
    subset["passes_cc"] = subset["christoffersen_cc_p"] > 0.05
    subset["passes_es_z1"] = subset["es_z1_p"] > 0.05
    subset["n_tests_passed"] = (
        subset[["passes_kupiec", "passes_independence", "passes_cc", "passes_es_z1"]].sum(axis=1)
    )

    subset = subset.sort_values(
        ["passes_cc", "n_tests_passed", "mean_var"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    subset.insert(0, "rank", np.arange(1, len(subset) + 1))
    return subset
