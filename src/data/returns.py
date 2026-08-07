"""Phase 2: portfolio P&L construction and stylized-fact diagnostics.

Two weighting conventions are built:

* **fixed** - rebalanced daily back to target weights, so the portfolio return is
  exactly ``sum_i w_i * r_i``. This linearity is what the parametric and Monte
  Carlo VaR models assume, so it is the primary series.
* **drifting** - buy and hold from the first day, weights drift with performance.
  Used only as a robustness check that the backtest conclusions are not an
  artifact of the rebalancing assumption.

Returns are simple (arithmetic), not log. Log returns do not aggregate across
assets - the log return of a portfolio is not the weighted sum of log returns -
so using them here would misstate the P&L that the VaR model is supposed to
cover.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch


def asset_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily simple returns, first row dropped."""
    return prices.pct_change().dropna(how="any")


def fixed_weight_returns(returns: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Daily-rebalanced portfolio return series."""
    vector = _weight_vector(returns.columns, weights)
    return pd.Series(returns.to_numpy() @ vector, index=returns.index, name="portfolio_return")


def drifting_weight_returns(returns: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Buy-and-hold portfolio return series with weights left to drift."""
    vector = _weight_vector(returns.columns, weights)
    growth = (1.0 + returns).cumprod()
    # Value of each initial dollar allocation through time, starting at the target weights.
    values = growth.to_numpy() * vector
    total = values.sum(axis=1)
    previous = np.concatenate([[1.0], total[:-1]])
    return pd.Series(total / previous - 1.0, index=returns.index, name="portfolio_return_drifting")


def _weight_vector(columns: pd.Index, weights: dict[str, float]) -> np.ndarray:
    missing = [column for column in columns if column not in weights]
    if missing:
        raise KeyError(f"no weight supplied for: {missing}")
    vector = np.array([weights[column] for column in columns], dtype=float)
    total = vector.sum()
    if not np.isclose(total, 1.0, atol=1e-8):
        raise ValueError(f"weights must sum to 1.0, got {total:.6f}")
    return vector


def sleeve_returns(returns: pd.DataFrame, weights: dict[str, float], sleeves: dict[str, str]) -> pd.DataFrame:
    """Weighted contribution of each sleeve to the portfolio return.

    Columns sum across to the fixed-weight portfolio return, which makes this the
    natural input to the later component-VaR decomposition.
    """
    contributions = returns.mul(pd.Series(weights), axis=1)
    grouped = contributions.T.groupby(pd.Series(sleeves)).sum().T
    return grouped.sort_index(axis=1)


def build_pnl(portfolio_return: pd.Series, notional: float) -> pd.Series:
    """Constant-notional daily P&L in currency units.

    The book is re-marked to the same notional every day, which is the standard
    VaR backtesting convention: it isolates changes in market risk from changes
    in portfolio size, so an exceedance always means the model was wrong rather
    than that the book grew.
    """
    return (portfolio_return * notional).rename("pnl")


def stylized_facts(series: pd.Series, lags: int = 10) -> dict[str, float]:
    """Distributional and dependence diagnostics for a return series.

    These are the tests that decide which VaR models are defensible. Excess
    kurtosis kills the normal model; Ljung-Box on squared returns and the ARCH-LM
    test establish volatility clustering, which is what motivates EWMA and GARCH
    over an unconditional historical simulation.
    """
    values = series.dropna()
    array = values.to_numpy()
    n = len(array)

    jb_stat, jb_p = stats.jarque_bera(array)
    lb_returns = acorr_ljungbox(values, lags=[lags], return_df=True)
    lb_squared = acorr_ljungbox(values**2, lags=[lags], return_df=True)
    arch_stat, arch_p, _, _ = het_arch(array, nlags=lags)

    return {
        "n_obs": n,
        "mean_daily": float(array.mean()),
        "vol_daily": float(array.std(ddof=1)),
        "vol_annualized": float(array.std(ddof=1) * np.sqrt(252)),
        "skewness": float(stats.skew(array)),
        "excess_kurtosis": float(stats.kurtosis(array, fisher=True)),
        "min": float(array.min()),
        "q01": float(np.quantile(array, 0.01)),
        "q05": float(np.quantile(array, 0.05)),
        "median": float(np.median(array)),
        "q95": float(np.quantile(array, 0.95)),
        "q99": float(np.quantile(array, 0.99)),
        "max": float(array.max()),
        "jarque_bera_stat": float(jb_stat),
        "jarque_bera_p": float(jb_p),
        f"ljung_box_returns_lag{lags}_stat": float(lb_returns["lb_stat"].iloc[0]),
        f"ljung_box_returns_lag{lags}_p": float(lb_returns["lb_pvalue"].iloc[0]),
        f"ljung_box_squared_lag{lags}_stat": float(lb_squared["lb_stat"].iloc[0]),
        f"ljung_box_squared_lag{lags}_p": float(lb_squared["lb_pvalue"].iloc[0]),
        f"arch_lm_lag{lags}_stat": float(arch_stat),
        f"arch_lm_lag{lags}_p": float(arch_p),
    }


def tail_comparison(series: pd.Series) -> pd.DataFrame:
    """Empirical vs normal-implied tail quantiles.

    Quantifies the cost of assuming normality: the ratio column is roughly the
    factor by which a Gaussian VaR understates the loss quantile.
    """
    values = series.dropna()
    mu = values.mean()
    sigma = values.std(ddof=1)

    rows = []
    for level in (0.90, 0.95, 0.99, 0.995):
        empirical = float(np.quantile(values, 1.0 - level))
        normal = float(mu + sigma * stats.norm.ppf(1.0 - level))
        rows.append(
            {
                "confidence": level,
                "empirical_quantile": empirical,
                "normal_quantile": normal,
                "empirical_over_normal": empirical / normal if normal != 0 else np.nan,
                "empirical_exceedance_rate": float((values < normal).mean()),
                "expected_exceedance_rate": 1.0 - level,
            }
        )
    return pd.DataFrame(rows)


def drawdown_series(portfolio_return: pd.Series) -> pd.Series:
    """Drawdown path of the cumulative portfolio value."""
    wealth = (1.0 + portfolio_return).cumprod()
    return (wealth / wealth.cummax() - 1.0).rename("drawdown")
