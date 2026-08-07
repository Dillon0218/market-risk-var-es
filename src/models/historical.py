"""Historical simulation VaR/ES models.

Historical simulation makes no distributional assumption: it reads the loss
quantile straight off the empirical distribution of the last ``window`` returns.
That is its strength (fat tails and skew come for free) and its weakness (it
cannot produce a loss larger than the worst day in the window, and it reacts to
a volatility change only with a lag equal to the window length).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from src.models.base import empirical_var_es, rolling_forecast, weighted_var_es


class HistoricalSimulation:
    """Equally-weighted historical simulation over a rolling window."""

    def __init__(self, window: int = 250) -> None:
        self.window = window
        self.name = f"HS-{window}"

    def run(
        self,
        portfolio_returns: pd.Series,
        asset_returns: pd.DataFrame,
        levels: Sequence[float],
    ) -> pd.DataFrame:
        return rolling_forecast(
            portfolio_returns,
            self.window,
            lambda history: empirical_var_es(history, levels),
            levels,
        )


class AgeWeightedHistoricalSimulation:
    """Boudoukh-Richardson-Whitelaw age-weighted historical simulation.

    Observation ``i`` days old gets probability proportional to ``decay**i``
    instead of the flat ``1/window``. This keeps the non-parametric shape of
    plain HS but lets the forecast respond to a volatility regime change without
    waiting for old calm days to drop out of the window.
    """

    def __init__(self, window: int = 500, decay: float = 0.99) -> None:
        if not 0.0 < decay <= 1.0:
            raise ValueError(f"decay must be in (0, 1], got {decay}")
        self.window = window
        self.decay = decay
        self.name = f"AWHS-{window}-lam{decay}"

        # Age 0 = most recent observation, which sits at the end of the window.
        ages = np.arange(window - 1, -1, -1, dtype=float)
        raw = decay**ages
        self._weights = raw / raw.sum()

    def run(
        self,
        portfolio_returns: pd.Series,
        asset_returns: pd.DataFrame,
        levels: Sequence[float],
    ) -> pd.DataFrame:
        weights = self._weights
        return rolling_forecast(
            portfolio_returns,
            self.window,
            lambda history: weighted_var_es(history, weights, levels),
            levels,
        )

    @property
    def effective_sample_size(self) -> float:
        """Kish effective sample size - how many equally-weighted days the
        weighting scheme is actually worth."""
        return float(1.0 / np.sum(self._weights**2))
