"""GARCH(1,1) VaR/ES, with filtered historical simulation innovations.

Filtered historical simulation (Barone-Adesi / Hull-White) is the model this
project expects to win, because it separates the two problems the phase 2
diagnostics identified and handles each with the right tool:

* **volatility clustering** -> a GARCH(1,1) recursion supplies the conditional
  scale for tomorrow
* **fat tails** -> the shape of the tail comes from the empirical distribution of
  the standardised residuals, not from an assumed density

Parameters are re-estimated every ``refit_every`` days rather than daily. Daily
re-estimation over a 19-year sample costs roughly 80x more compute for
parameters that move very little between fits, and periodic recalibration is
what a real risk system does. Between refits the variance recursion is still
updated with every day's realised return, so the *forecast* is genuinely daily -
only the parameters are stale, and never by more than ``refit_every`` days.
"""

from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from src.models.base import _tag, forecast_columns

# arch works best on percent-scale data; daily simple returns are ~1e-3 and
# produce ill-conditioned optimisations without rescaling.
_SCALE = 100.0


class GarchModel:
    """Rolling GARCH(1,1) with selectable innovation distribution.

    ``innovation='fhs'`` bootstraps the standardised residuals (filtered
    historical simulation); ``innovation='t'`` uses the fitted Student-t
    quantile; ``innovation='normal'`` uses the Gaussian quantile.
    """

    def __init__(
        self,
        window: int = 1000,
        min_window: int = 250,
        refit_every: int = 20,
        innovation: str = "fhs",
        dist: str = "t",
    ) -> None:
        if innovation not in {"fhs", "t", "normal"}:
            raise ValueError(f"unknown innovation {innovation!r}")
        if min_window > window:
            raise ValueError(f"min_window {min_window} exceeds window {window}")
        # The estimation window expands from `min_window` and is then capped at
        # `window`. A fixed 1000-day burn-in would push the first forecast to
        # 2011 and silently drop the 2008 crisis - the single most informative
        # stretch in the sample - out of the common evaluation window.
        self.window = window
        self.min_window = min_window
        self.refit_every = refit_every
        self.innovation = innovation
        self.dist = dist
        suffix = {"fhs": "FHS", "t": "t", "normal": "n"}[innovation]
        self.name = f"GARCH-{suffix}"
        self.sigma_path: pd.Series | None = None
        self.params_path: pd.DataFrame | None = None

    def run(
        self,
        portfolio_returns: pd.Series,
        asset_returns: pd.DataFrame,
        levels: Sequence[float],
    ) -> pd.DataFrame:
        from arch import arch_model  # imported lazily so the rest of the suite runs without it

        values = portfolio_returns.to_numpy() * _SCALE
        n = len(values)
        if self.min_window >= n:
            raise ValueError(f"min_window {self.min_window} is not shorter than the sample ({n} obs)")

        records: list[dict[str, float]] = []
        sigmas: list[float] = []
        param_rows: list[dict[str, float]] = []
        index = portfolio_returns.index[self.min_window :]

        mu = omega = alpha = beta = nu = np.nan
        residuals = np.empty(0)
        variance_prev = np.nan
        eps_prev = np.nan

        for position, t in enumerate(range(self.min_window, n)):
            if position % self.refit_every == 0:
                # Refit on the most recent observations, all strictly before day
                # t. Early in the sample this is everything available; once the
                # history exceeds `window` it becomes a rolling window.
                train = values[max(0, t - self.window) : t]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    result = arch_model(
                        train, mean="Constant", vol="GARCH", p=1, q=1, dist=self.dist
                    ).fit(disp="off", show_warning=False)

                params = result.params
                mu = float(params.get("mu", 0.0))
                omega = float(params["omega"])
                alpha = float(params["alpha[1]"])
                beta = float(params["beta[1]"])
                nu = float(params.get("nu", np.nan))
                residuals = np.asarray(result.std_resid, dtype=float)
                residuals = residuals[np.isfinite(residuals)]

                # Conditional variance for day t-1, and that day's shock, are the
                # seeds for rolling the recursion forward to day t.
                variance_prev = float(np.asarray(result.conditional_volatility)[-1] ** 2)
                eps_prev = float(train[-1] - mu)

                param_rows.append(
                    {
                        "date": index[position],
                        "mu": mu / _SCALE,
                        "omega": omega,
                        "alpha": alpha,
                        "beta": beta,
                        "persistence": alpha + beta,
                        "nu": nu,
                    }
                )
            else:
                eps_prev = float(values[t - 1] - mu)

            variance = omega + alpha * eps_prev**2 + beta * variance_prev
            sigma = float(np.sqrt(variance))

            records.append(self._quantiles(mu, sigma, residuals, nu, levels))
            sigmas.append(sigma / _SCALE)
            variance_prev = variance

        frame = pd.DataFrame.from_records(records, index=index)[forecast_columns(levels)]
        self.sigma_path = pd.Series(sigmas, index=index, name="garch_sigma")
        self.params_path = pd.DataFrame(param_rows).set_index("date")
        return frame

    def _quantiles(
        self,
        mu: float,
        sigma: float,
        residuals: np.ndarray,
        nu: float,
        levels: Sequence[float],
    ) -> dict[str, float]:
        """VaR/ES for one day, converted back out of percent scale."""
        output: dict[str, float] = {}
        for level in levels:
            tag = _tag(level)
            tail = 1.0 - level

            if self.innovation == "fhs":
                z_quantile = float(np.quantile(residuals, tail))
                tail_residuals = residuals[residuals <= z_quantile]
                z_es = float(tail_residuals.mean()) if tail_residuals.size else z_quantile
            elif self.innovation == "t":
                safe_nu = max(nu, 2.05) if np.isfinite(nu) else 5.0
                unit = np.sqrt((safe_nu - 2.0) / safe_nu)
                raw = stats.t.ppf(tail, safe_nu)
                z_quantile = raw * unit
                z_es = -((safe_nu + raw**2) / (safe_nu - 1.0)) * stats.t.pdf(raw, safe_nu) / tail * unit
            else:
                z_quantile = stats.norm.ppf(tail)
                z_es = -stats.norm.pdf(z_quantile) / tail

            output[f"var_{tag}"] = -(mu + sigma * z_quantile) / _SCALE
            output[f"es_{tag}"] = -(mu + sigma * z_es) / _SCALE
        return output
