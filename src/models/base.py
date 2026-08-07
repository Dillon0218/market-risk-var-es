"""Walk-forward forecasting engine shared by every VaR/ES model.

Sign convention, applied everywhere in this project:

* returns are simple returns, negative = loss
* **VaR and ES are reported as positive loss magnitudes**, so ``var_99 = 0.021``
  means "a 1-day loss of 2.1% of the book"
* an **exceedance** on day t is ``portfolio_return[t] < -var[t]``

Every forecast for day ``t`` is built only from information available at the
close of day ``t-1``. The engine enforces this by construction: an estimator
never receives the row it is forecasting.
"""

from __future__ import annotations

from typing import Callable, Protocol, Sequence

import numpy as np
import pandas as pd

LEVELS: tuple[float, ...] = (0.95, 0.99)

# An estimator maps a window of past portfolio returns to a dict of forecasts,
# e.g. {"var_95": 0.012, "es_95": 0.018, "var_99": 0.021, "es_99": 0.028}.
Estimator = Callable[[np.ndarray], dict[str, float]]


class VaRModel(Protocol):
    """Any model that can produce a walk-forward VaR/ES path."""

    name: str

    def run(
        self,
        portfolio_returns: pd.Series,
        asset_returns: pd.DataFrame,
        levels: Sequence[float],
    ) -> pd.DataFrame:
        """Return a frame indexed by forecast date with var_/es_ columns."""
        ...


def forecast_columns(levels: Sequence[float]) -> list[str]:
    columns: list[str] = []
    for level in levels:
        tag = _tag(level)
        columns.extend([f"var_{tag}", f"es_{tag}"])
    return columns


def _tag(level: float) -> str:
    """Column suffix for a confidence level: 0.95 -> '95', 0.995 -> '995'."""
    text = f"{level * 100:g}".replace(".", "")
    return text


def rolling_forecast(
    portfolio_returns: pd.Series,
    window: int,
    estimator: Estimator,
    levels: Sequence[float],
) -> pd.DataFrame:
    """Apply ``estimator`` to a rolling window of past returns.

    The forecast dated ``t`` uses returns ``[t-window, t-1]`` inclusive, so the
    realised return on day ``t`` is genuinely out of sample.
    """
    values = portfolio_returns.to_numpy()
    n = len(values)
    if window >= n:
        raise ValueError(f"window {window} is not shorter than the sample ({n} obs)")

    records = [estimator(values[start : start + window]) for start in range(n - window)]
    frame = pd.DataFrame.from_records(records, index=portfolio_returns.index[window:])
    return frame[forecast_columns(levels)]


def empirical_var_es(sample: np.ndarray, levels: Sequence[float]) -> dict[str, float]:
    """VaR and ES from an empirical or simulated sample of returns.

    ES is the average loss *given* the VaR level is breached, so it is taken over
    the observations at or below the VaR quantile. When the sample is small the
    tail can hold very few points - that thinness is itself a model risk and is
    quantified in the phase 5 sensitivity analysis.
    """
    output: dict[str, float] = {}
    for level in levels:
        tag = _tag(level)
        quantile = float(np.quantile(sample, 1.0 - level))
        tail = sample[sample <= quantile]
        output[f"var_{tag}"] = -quantile
        output[f"es_{tag}"] = -float(tail.mean()) if tail.size else -quantile
    return output


def weighted_var_es(
    sample: np.ndarray,
    weights: np.ndarray,
    levels: Sequence[float],
) -> dict[str, float]:
    """VaR and ES from a probability-weighted sample.

    Used by age-weighted historical simulation. The sample is sorted from worst
    to best and weights are accumulated until the tail probability is reached;
    the return at which that happens is the VaR.
    """
    order = np.argsort(sample)
    sorted_sample = sample[order]
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights)

    output: dict[str, float] = {}
    for level in levels:
        tag = _tag(level)
        target = 1.0 - level
        index = int(np.searchsorted(cumulative, target, side="left"))
        index = min(index, len(sorted_sample) - 1)
        output[f"var_{tag}"] = -float(sorted_sample[index])

        tail_weights = sorted_weights[: index + 1]
        tail_values = sorted_sample[: index + 1]
        total = tail_weights.sum()
        output[f"es_{tag}"] = (
            -float(np.dot(tail_values, tail_weights) / total) if total > 0 else -float(sorted_sample[index])
        )
    return output
