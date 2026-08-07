"""VaR coverage backtests: Kupiec, Christoffersen, and the Basel traffic light.

A VaR model makes exactly one falsifiable claim: losses should breach the
forecast on a known fraction of days, and those breaches should be unpredictable.
The tests here take that claim apart into its two halves.

* **Kupiec (1995) POF** - unconditional coverage. Are there the right *number* of
  exceedances? Catches a model that is systematically too tight or too loose.
* **Christoffersen (1998) independence** - are exceedances *spread out*, or do
  they arrive in clusters? A model can pass Kupiec and still be dangerous: 12
  exceedances is the right count over 1200 days, but if all 12 land in the same
  fortnight the model was blind exactly when it mattered.
* **Conditional coverage** - the joint test, the sum of the two above.

The independence test is the one that separates the models here, because
clustered exceedances are the direct signature of ignoring volatility
clustering - which phase 2 established at p = 1.3e-232.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# Basel Committee traffic-light zones for 99% VaR over 250 trading days, and the
# capital multiplier add-on each zone triggers.
_BASEL_MULTIPLIER = {0: 3.00, 1: 3.00, 2: 3.00, 3: 3.00, 4: 3.00,
                     5: 3.40, 6: 3.50, 7: 3.65, 8: 3.75, 9: 3.85}
_BASEL_RED_MULTIPLIER = 4.00
_BASEL_GREEN_MAX = 4
_BASEL_YELLOW_MAX = 9


def exceedances(actual: pd.Series, var: pd.Series) -> pd.Series:
    """Boolean exceedance series: realised loss worse than the VaR forecast.

    ``var`` is a positive loss magnitude, so a breach is ``actual < -var``.
    """
    aligned_actual, aligned_var = actual.align(var, join="inner")
    return (aligned_actual < -aligned_var).rename("exceedance")


def kupiec_pof(hits: pd.Series, level: float) -> dict[str, float]:
    """Kupiec proportion-of-failures test. LR ~ chi2(1) under correct coverage."""
    n = int(len(hits))
    x = int(hits.sum())
    p = 1.0 - level

    if n == 0:
        return {"n": 0, "n_exceedances": 0, "observed_rate": np.nan,
                "expected_rate": p, "kupiec_lr": np.nan, "kupiec_p": np.nan}

    pi_hat = x / n
    log_null = _binomial_loglik(x, n, p)
    log_alt = _binomial_loglik(x, n, pi_hat)
    lr = -2.0 * (log_null - log_alt)
    lr = max(lr, 0.0)

    return {
        "n": n,
        "n_exceedances": x,
        "observed_rate": pi_hat,
        "expected_rate": p,
        "expected_exceedances": n * p,
        "kupiec_lr": float(lr),
        "kupiec_p": float(1.0 - stats.chi2.cdf(lr, df=1)),
    }


def christoffersen_independence(hits: pd.Series) -> dict[str, float]:
    """Christoffersen Markov independence test. LR ~ chi2(1).

    Compares a first-order Markov chain on the hit sequence against an
    independent Bernoulli. ``p10`` is the probability of an exceedance following
    a quiet day and ``p11`` the probability of one following another exceedance;
    when ``p11`` markedly exceeds ``p10`` the breaches are clustering.
    """
    values = hits.to_numpy().astype(int)
    if len(values) < 2:
        return {"christoffersen_ind_lr": np.nan, "christoffersen_ind_p": np.nan,
                "p10": np.nan, "p11": np.nan}

    previous, current = values[:-1], values[1:]
    n00 = int(np.sum((previous == 0) & (current == 0)))
    n01 = int(np.sum((previous == 0) & (current == 1)))
    n10 = int(np.sum((previous == 1) & (current == 0)))
    n11 = int(np.sum((previous == 1) & (current == 1)))

    p01 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0.0
    p11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0.0
    p_pooled = (n01 + n11) / (n00 + n01 + n10 + n11)

    log_alt = (_xlogy(n01, p01) + _xlogy(n00, 1 - p01)
               + _xlogy(n11, p11) + _xlogy(n10, 1 - p11))
    log_null = _xlogy(n01 + n11, p_pooled) + _xlogy(n00 + n10, 1 - p_pooled)

    lr = max(-2.0 * (log_null - log_alt), 0.0)
    return {
        "christoffersen_ind_lr": float(lr),
        "christoffersen_ind_p": float(1.0 - stats.chi2.cdf(lr, df=1)),
        "p10": float(p01),   # P(exceedance | no exceedance yesterday)
        "p11": float(p11),   # P(exceedance | exceedance yesterday)
        "n_consecutive_pairs": n11,
    }


def christoffersen_conditional_coverage(hits: pd.Series, level: float) -> dict[str, float]:
    """Joint test of correct coverage and independence. LR ~ chi2(2)."""
    pof = kupiec_pof(hits, level)
    independence = christoffersen_independence(hits)

    lr_uc = pof["kupiec_lr"]
    lr_ind = independence["christoffersen_ind_lr"]
    if np.isnan(lr_uc) or np.isnan(lr_ind):
        lr_cc = np.nan
        p_cc = np.nan
    else:
        lr_cc = lr_uc + lr_ind
        p_cc = float(1.0 - stats.chi2.cdf(lr_cc, df=2))

    return {**pof, **independence, "christoffersen_cc_lr": lr_cc, "christoffersen_cc_p": p_cc}


def basel_zone(n_exceedances: int) -> str:
    """Traffic-light zone for an exceedance count over a 250-day window."""
    if n_exceedances <= _BASEL_GREEN_MAX:
        return "green"
    if n_exceedances <= _BASEL_YELLOW_MAX:
        return "yellow"
    return "red"


def basel_multiplier(n_exceedances: int) -> float:
    """Capital multiplier implied by a 250-day exceedance count."""
    return _BASEL_MULTIPLIER.get(n_exceedances, _BASEL_RED_MULTIPLIER)


def basel_traffic_light(hits: pd.Series, window: int = 250) -> dict[str, float]:
    """Rolling Basel assessment over the whole backtest.

    A single end-of-sample zone is a coin flip on where the sample happens to
    end, so this reports the share of all 250-day windows landing in each zone -
    a far more honest summary of how often the model would have triggered a
    capital add-on.
    """
    if len(hits) < window:
        return {"basel_windows": 0, "basel_green_share": np.nan, "basel_yellow_share": np.nan,
                "basel_red_share": np.nan, "basel_final_zone": "n/a",
                "basel_worst_zone": "n/a", "basel_mean_multiplier": np.nan}

    counts = hits.rolling(window).sum().dropna()
    zones = counts.map(lambda count: basel_zone(int(count)))
    multipliers = counts.map(lambda count: basel_multiplier(int(count)))
    shares = zones.value_counts(normalize=True)

    worst = "red" if shares.get("red", 0) > 0 else ("yellow" if shares.get("yellow", 0) > 0 else "green")
    return {
        "basel_windows": int(len(counts)),
        "basel_green_share": float(shares.get("green", 0.0)),
        "basel_yellow_share": float(shares.get("yellow", 0.0)),
        "basel_red_share": float(shares.get("red", 0.0)),
        "basel_final_zone": str(zones.iloc[-1]),
        "basel_worst_zone": worst,
        "basel_max_250d_exceedances": int(counts.max()),
        "basel_mean_multiplier": float(multipliers.mean()),
    }


def exceedance_severity(actual: pd.Series, var: pd.Series, hits: pd.Series) -> dict[str, float]:
    """How bad the breaches were when they happened.

    Coverage tests only count breaches; a validator also needs to know their
    size. ``mean_breach_ratio`` is the average realised loss on a breach day as a
    multiple of the VaR that was supposed to bound it.
    """
    aligned_actual, aligned_var = actual.align(var, join="inner")
    breached = hits.reindex(aligned_actual.index, fill_value=False)

    if not breached.any():
        return {"mean_breach_ratio": np.nan, "max_breach_ratio": np.nan,
                "worst_breach_loss": np.nan, "total_breach_loss": 0.0}

    losses = -aligned_actual[breached]
    bounds = aligned_var[breached]
    ratios = losses / bounds

    return {
        "mean_breach_ratio": float(ratios.mean()),
        "max_breach_ratio": float(ratios.max()),
        "worst_breach_loss": float(losses.max()),
        "total_breach_loss": float(losses.sum()),
    }


def _binomial_loglik(x: int, n: int, p: float) -> float:
    """Binomial log-likelihood kernel, safe at p in {0, 1}."""
    return _xlogy(x, p) + _xlogy(n - x, 1.0 - p)


def _xlogy(count: int, probability: float) -> float:
    """``count * log(probability)`` with the convention 0 * log(0) = 0."""
    if count == 0:
        return 0.0
    if probability <= 0.0:
        return -np.inf
    return float(count * np.log(probability))
