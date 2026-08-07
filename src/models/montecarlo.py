"""Multivariate Monte Carlo VaR/ES.

Every other model in the suite collapses the book to a single P&L series first
and then models that series. This one keeps the eight assets separate: it
forecasts the full covariance matrix, simulates correlated asset returns, and
only then aggregates to the portfolio.

That distinction matters for a real trading book. A univariate model cannot
answer "what happens if equity-rates correlation flips sign", cannot be
decomposed into per-desk contributions, and has to be refitted from scratch when
positions change. This one prices a new set of weights without re-estimating
anything - which is exactly what an intraday what-if or a limit check needs.

The covariance forecast is EWMA (RiskMetrics), so correlations move with the
market rather than being averaged over the whole window.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from src.models.base import empirical_var_es, forecast_columns

_JITTER = 1e-12


class MonteCarloMultivariate:
    """EWMA covariance + multivariate normal or Student-t simulation."""

    def __init__(
        self,
        weights: dict[str, float],
        lam: float = 0.94,
        window: int = 250,
        n_sims: int = 10_000,
        distribution: str = "t",
        df: float = 5.0,
        seed: int = 20260807,
    ) -> None:
        if distribution not in {"normal", "t"}:
            raise ValueError(f"unknown distribution {distribution!r}")
        self.weights = weights
        self.lam = lam
        self.window = window
        self.n_sims = n_sims
        self.distribution = distribution
        self.df = df
        self.seed = seed
        self.name = f"MC-{distribution}" if distribution == "normal" else f"MC-t{df:g}"
        self.correlation_path: pd.Series | None = None

    def run(
        self,
        portfolio_returns: pd.Series,
        asset_returns: pd.DataFrame,
        levels: Sequence[float],
    ) -> pd.DataFrame:
        columns = list(asset_returns.columns)
        weight_vector = np.array([self.weights[c] for c in columns], dtype=float)
        matrix = asset_returns.to_numpy()
        n, k = matrix.shape

        if self.window >= n:
            raise ValueError(f"window {self.window} is not shorter than the sample ({n} obs)")

        covariance = np.cov(matrix[: self.window], rowvar=False)
        rng = np.random.default_rng(self.seed)

        # Scaling that makes the multivariate t have exactly the target covariance.
        unit = np.sqrt((self.df - 2.0) / self.df) if self.distribution == "t" and self.df > 2 else 1.0

        records: list[dict[str, float]] = []
        equity_rates_corr: list[float] = []
        index = asset_returns.index[self.window :]

        for t in range(self.window, n):
            shock = matrix[t - 1]
            covariance = self.lam * covariance + (1.0 - self.lam) * np.outer(shock, shock)

            chol = self._cholesky(covariance)
            normals = rng.standard_normal((self.n_sims, k))
            if self.distribution == "t":
                mixing = rng.chisquare(self.df, size=(self.n_sims, 1))
                normals = normals * np.sqrt(self.df / mixing) * unit

            simulated_assets = normals @ chol.T
            simulated_portfolio = simulated_assets @ weight_vector
            records.append(empirical_var_es(simulated_portfolio, levels))

            equity_rates_corr.append(self._corr(covariance, columns, "SPY", "TLT"))

        frame = pd.DataFrame.from_records(records, index=index)[forecast_columns(levels)]
        self.correlation_path = pd.Series(equity_rates_corr, index=index, name="corr_SPY_TLT")
        return frame

    @staticmethod
    def _cholesky(covariance: np.ndarray) -> np.ndarray:
        """Cholesky factor, repaired if the EWMA update loses positive definiteness."""
        try:
            return np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError:
            # Clip negative eigenvalues and rebuild - an EWMA covariance can go
            # slightly indefinite from floating point error after a large shock.
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            eigenvalues = np.clip(eigenvalues, _JITTER, None)
            repaired = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
            return np.linalg.cholesky(repaired)

    @staticmethod
    def _corr(covariance: np.ndarray, columns: list[str], a: str, b: str) -> float:
        if a not in columns or b not in columns:
            return float("nan")
        i, j = columns.index(a), columns.index(b)
        denominator = np.sqrt(covariance[i, i] * covariance[j, j])
        return float(covariance[i, j] / denominator) if denominator > 0 else float("nan")
