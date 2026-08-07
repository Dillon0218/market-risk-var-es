"""Risk decomposition: where the portfolio's tail risk actually comes from.

A single portfolio VaR number cannot be managed. To act on it a risk manager
needs to know which sleeve is producing it, which is what Euler allocation
provides.

The decomposition is exact for ES and only approximate for VaR, and the reason
is a genuine mathematical property rather than an implementation shortcut. ES is
an average over a *region* of the loss distribution, so the contributions of the
assets to that average add up exactly:

    ES_p = sum_i w_i * E[-r_i | r_p <= -VaR_p]

VaR is a single *point* on the distribution, so the equivalent conditional
expectation has to be estimated from a neighbourhood of days around the
quantile, and the components only add up to the total approximately. This is one
more reason ES is the better risk measure to manage a book with, and it is why
Basel FRTB moved from VaR to ES.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def component_es(
    asset_returns: pd.DataFrame,
    portfolio_returns: pd.Series,
    weights: dict[str, float],
    level: float = 0.99,
) -> pd.DataFrame:
    """Euler decomposition of historical ES onto the individual assets.

    Contributions sum exactly to the portfolio ES, so ``contribution_share`` is a
    true percentage split of tail risk.
    """
    aligned_assets, aligned_portfolio = asset_returns.align(portfolio_returns, join="inner", axis=0)
    threshold = float(np.quantile(aligned_portfolio, 1.0 - level))
    tail_days = aligned_portfolio <= threshold

    if not tail_days.any():
        raise ValueError(f"no observations in the {1 - level:.1%} tail")

    weight_series = pd.Series(weights).reindex(aligned_assets.columns)
    tail_asset_returns = aligned_assets.loc[tail_days]

    # Expected loss of each asset conditional on the portfolio being in its tail.
    conditional_loss = -tail_asset_returns.mean()
    contribution = weight_series * conditional_loss
    portfolio_es = -float(aligned_portfolio[tail_days].mean())

    frame = pd.DataFrame(
        {
            "weight": weight_series,
            "conditional_mean_loss": conditional_loss,
            "component_es": contribution,
            "contribution_share": contribution / portfolio_es,
            "standalone_es": -aligned_assets.apply(lambda column: column[column <= np.quantile(column, 1 - level)].mean()),
        }
    )
    frame["diversification_ratio"] = frame["component_es"] / (frame["weight"] * frame["standalone_es"])
    frame.index.name = "asset"
    return frame


def component_var(
    asset_returns: pd.DataFrame,
    portfolio_returns: pd.Series,
    weights: dict[str, float],
    level: float = 0.99,
    bandwidth: float = 0.10,
) -> pd.DataFrame:
    """Approximate Euler decomposition of historical VaR.

    ``bandwidth`` sets the neighbourhood around the VaR quantile used to estimate
    ``E[r_i | r_p = -VaR_p]``; 0.10 means the middle 10% of observations centred
    on the quantile rank. The resulting components sum to the total only
    approximately, and ``sum_check`` in the output reports how closely.
    """
    aligned_assets, aligned_portfolio = asset_returns.align(portfolio_returns, join="inner", axis=0)
    n = len(aligned_portfolio)

    ranks = aligned_portfolio.rank(pct=True)
    target = 1.0 - level
    half = bandwidth / 2.0
    neighbourhood = (ranks >= max(target - half, 0.0)) & (ranks <= min(target + half, 1.0))

    if neighbourhood.sum() < 5:
        # Widen just enough to get a usable estimate in very short samples.
        k = max(5, int(0.02 * n))
        neighbourhood = ranks <= ranks.nsmallest(k).max()

    weight_series = pd.Series(weights).reindex(aligned_assets.columns)
    conditional_loss = -aligned_assets.loc[neighbourhood].mean()
    contribution = weight_series * conditional_loss
    portfolio_var = -float(np.quantile(aligned_portfolio, target))

    frame = pd.DataFrame(
        {
            "weight": weight_series,
            "marginal_var": conditional_loss,
            "component_var": contribution,
            "contribution_share": contribution / contribution.sum(),
        }
    )
    frame.attrs["portfolio_var"] = portfolio_var
    frame.attrs["sum_check"] = float(contribution.sum() / portfolio_var)
    frame.attrs["n_neighbourhood"] = int(neighbourhood.sum())
    frame.index.name = "asset"
    return frame


def incremental_var(
    asset_returns: pd.DataFrame,
    weights: dict[str, float],
    sleeves: dict[str, str],
    level: float = 0.99,
) -> pd.DataFrame:
    """Effect on portfolio VaR/ES of removing each sleeve entirely.

    Answers the question a desk head actually asks: what is this book costing us
    in risk terms? The remaining assets are re-scaled to keep the book fully
    invested, so this isolates the sleeve's risk contribution from the effect of
    simply holding cash.
    """
    full_var, full_es = _var_es(_portfolio(asset_returns, weights), level)

    rows = []
    for sleeve in sorted(set(sleeves.values())):
        remaining = {t: w for t, w in weights.items() if sleeves.get(t) != sleeve}
        if not remaining:
            continue
        total = sum(remaining.values())
        rescaled = {t: w / total for t, w in remaining.items()}

        subset = asset_returns[list(rescaled)]
        reduced_var, reduced_es = _var_es(_portfolio(subset, rescaled), level)

        rows.append(
            {
                "sleeve": sleeve,
                "sleeve_weight": round(sum(w for t, w in weights.items() if sleeves.get(t) == sleeve), 4),
                "portfolio_var": full_var,
                "var_without_sleeve": reduced_var,
                "incremental_var": full_var - reduced_var,
                "incremental_var_pct": (full_var - reduced_var) / full_var,
                "incremental_es": full_es - reduced_es,
                "incremental_es_pct": (full_es - reduced_es) / full_es,
            }
        )
    return pd.DataFrame(rows).sort_values("incremental_var", ascending=False).reset_index(drop=True)


def rolling_component_es(
    asset_returns: pd.DataFrame,
    weights: dict[str, float],
    sleeves: dict[str, str],
    level: float = 0.99,
    window: int = 500,
    step: int = 21,
) -> pd.DataFrame:
    """Sleeve share of tail risk through time.

    A static decomposition hides the most important fact about a multi-asset
    book: the source of its tail risk moves. Rates are a diversifier for most of
    this sample and then become a risk contributor in 2022, when stocks and
    bonds fall together.
    """
    portfolio = _portfolio(asset_returns, weights)
    records = []

    for end in range(window, len(asset_returns) + 1, step):
        window_assets = asset_returns.iloc[end - window : end]
        window_portfolio = portfolio.iloc[end - window : end]
        try:
            components = component_es(window_assets, window_portfolio, weights, level)
        except ValueError:
            continue

        shares = components["contribution_share"]
        by_sleeve = shares.groupby(pd.Series(sleeves).reindex(shares.index)).sum()
        records.append({"date": asset_returns.index[end - 1], **by_sleeve.to_dict()})

    return pd.DataFrame(records).set_index("date")


def _portfolio(asset_returns: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    vector = pd.Series(weights).reindex(asset_returns.columns).to_numpy()
    return pd.Series(asset_returns.to_numpy() @ vector, index=asset_returns.index)


def _var_es(series: pd.Series, level: float) -> tuple[float, float]:
    quantile = float(np.quantile(series, 1.0 - level))
    tail = series[series <= quantile]
    return -quantile, -float(tail.mean())
