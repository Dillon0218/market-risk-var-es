"""Parametric VaR/ES models: normal, Student-t, and EWMA.

These assume a distributional family and estimate its parameters from recent
data. The normal model is the regulatory straw man - it is what the phase 2
diagnostics predict will fail, and the backtests confirm how. Student-t keeps
the closed form but adds a tail-thickness parameter. EWMA (RiskMetrics) keeps
the normal shape but replaces the flat-window variance with an exponentially
weighted one, so it reacts to volatility clustering.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from src.models.base import _tag, forecast_columns, rolling_forecast


def normal_var_es(mu: float, sigma: float, levels: Sequence[float]) -> dict[str, float]:
    """Closed-form normal VaR and ES as positive loss magnitudes.

    ES uses the standard Gaussian result ``E[X | X <= q] = mu - sigma * phi(z)/(1-a)``.
    """
    output: dict[str, float] = {}
    for level in levels:
        tag = _tag(level)
        tail = 1.0 - level
        z = stats.norm.ppf(tail)
        output[f"var_{tag}"] = -(mu + sigma * z)
        output[f"es_{tag}"] = -(mu - sigma * stats.norm.pdf(z) / tail)
    return output


def student_t_var_es(
    loc: float,
    scale: float,
    df: float,
    levels: Sequence[float],
) -> dict[str, float]:
    """Closed-form Student-t VaR and ES as positive loss magnitudes.

    For ``T ~ t(df)`` the lower-tail mean is
    ``E[T | T <= q] = -((df + q^2) / (df - 1)) * f(q) / (1 - a)``,
    which requires ``df > 1`` for the mean to exist at all.
    """
    output: dict[str, float] = {}
    safe_df = max(float(df), 1.05)
    for level in levels:
        tag = _tag(level)
        tail = 1.0 - level
        quantile = stats.t.ppf(tail, safe_df)
        output[f"var_{tag}"] = -(loc + scale * quantile)

        standardized_es = -((safe_df + quantile**2) / (safe_df - 1.0)) * stats.t.pdf(quantile, safe_df) / tail
        output[f"es_{tag}"] = -(loc + scale * standardized_es)
    return output


class NormalParametric:
    """Variance-covariance VaR with a rolling mean and standard deviation."""

    def __init__(self, window: int = 250, zero_mean: bool = False) -> None:
        self.window = window
        self.zero_mean = zero_mean
        self.name = f"Normal-{window}"

    def run(
        self,
        portfolio_returns: pd.Series,
        asset_returns: pd.DataFrame,
        levels: Sequence[float],
    ) -> pd.DataFrame:
        def estimate(history: np.ndarray) -> dict[str, float]:
            mu = 0.0 if self.zero_mean else float(history.mean())
            sigma = float(history.std(ddof=1))
            return normal_var_es(mu, sigma, levels)

        return rolling_forecast(portfolio_returns, self.window, estimate, levels)


class StudentTParametric:
    """Student-t VaR with degrees of freedom re-estimated on each window.

    The df estimate is the interesting output: on this book it settles in the
    3-5 range, which is the parametric restatement of the phase 2 kurtosis
    result. df is floored at 2.05 so that the variance - and therefore ES -
    stays finite.
    """

    def __init__(self, window: int = 250, min_df: float = 2.05) -> None:
        self.window = window
        self.min_df = min_df
        self.name = f"StudentT-{window}"
        self.fitted_df: pd.Series | None = None

    def run(
        self,
        portfolio_returns: pd.Series,
        asset_returns: pd.DataFrame,
        levels: Sequence[float],
    ) -> pd.DataFrame:
        degrees: list[float] = []

        def estimate(history: np.ndarray) -> dict[str, float]:
            df, loc, scale = stats.t.fit(history)
            df = max(float(df), self.min_df)
            degrees.append(df)
            return student_t_var_es(float(loc), float(scale), df, levels)

        frame = rolling_forecast(portfolio_returns, self.window, estimate, levels)
        self.fitted_df = pd.Series(degrees, index=frame.index, name="fitted_df")
        return frame


class EWMANormal:
    """RiskMetrics EWMA volatility with a normal quantile.

    ``sigma_t^2 = lam * sigma_{t-1}^2 + (1 - lam) * r_{t-1}^2``, seeded with the
    sample variance of the first ``window`` observations. The recursion runs over
    the whole path rather than a rolling window, so this model is implemented
    directly instead of through ``rolling_forecast``.

    lam = 0.94 is the RiskMetrics daily default; its half-life is about 11 days,
    versus roughly 125 for an equally-weighted 250-day window.
    """

    def __init__(self, lam: float = 0.94, window: int = 250, zero_mean: bool = True) -> None:
        if not 0.0 < lam < 1.0:
            raise ValueError(f"lam must be in (0, 1), got {lam}")
        self.lam = lam
        self.window = window
        self.zero_mean = zero_mean
        self.name = f"EWMA-{lam}"
        self.sigma_path: pd.Series | None = None

    def run(
        self,
        portfolio_returns: pd.Series,
        asset_returns: pd.DataFrame,
        levels: Sequence[float],
    ) -> pd.DataFrame:
        values = portfolio_returns.to_numpy()
        n = len(values)

        variance = float(np.var(values[: self.window], ddof=1))
        sigmas = np.empty(n - self.window)
        records = []

        for position, t in enumerate(range(self.window, n)):
            # Update with yesterday's return, then forecast today.
            variance = self.lam * variance + (1.0 - self.lam) * values[t - 1] ** 2
            sigma = float(np.sqrt(variance))
            sigmas[position] = sigma
            mu = 0.0 if self.zero_mean else float(values[t - self.window : t].mean())
            records.append(normal_var_es(mu, sigma, levels))

        index = portfolio_returns.index[self.window :]
        self.sigma_path = pd.Series(sigmas, index=index, name="ewma_sigma")
        return pd.DataFrame.from_records(records, index=index)[forecast_columns(levels)]


class EWMAStudentT(EWMANormal):
    """EWMA volatility scaled by a Student-t quantile instead of a normal one.

    Separates the two things EWMA-normal conflates: conditional volatility
    (which EWMA gets right) and tail shape (which the normal quantile gets
    wrong). df is estimated once on the first ``window`` observations of
    standardised returns and held fixed.
    """

    def __init__(self, lam: float = 0.94, window: int = 250, df: float | None = None) -> None:
        super().__init__(lam=lam, window=window, zero_mean=True)
        self.df = df
        self.name = f"EWMA-t-{lam}"

    def run(
        self,
        portfolio_returns: pd.Series,
        asset_returns: pd.DataFrame,
        levels: Sequence[float],
    ) -> pd.DataFrame:
        values = portfolio_returns.to_numpy()
        n = len(values)

        if self.df is None:
            burn_in = values[: self.window]
            fitted_df, _, _ = stats.t.fit(burn_in / burn_in.std(ddof=1))
            self.df = max(float(fitted_df), 2.05)

        # Scale so the t distribution has unit variance, letting sigma carry the scale.
        unit_scale = np.sqrt((self.df - 2.0) / self.df) if self.df > 2.0 else 1.0

        variance = float(np.var(values[: self.window], ddof=1))
        sigmas = np.empty(n - self.window)
        records = []

        for position, t in enumerate(range(self.window, n)):
            variance = self.lam * variance + (1.0 - self.lam) * values[t - 1] ** 2
            sigma = float(np.sqrt(variance))
            sigmas[position] = sigma
            records.append(student_t_var_es(0.0, sigma * unit_scale, self.df, levels))

        index = portfolio_returns.index[self.window :]
        self.sigma_path = pd.Series(sigmas, index=index, name="ewma_sigma")
        return pd.DataFrame.from_records(records, index=index)[forecast_columns(levels)]
