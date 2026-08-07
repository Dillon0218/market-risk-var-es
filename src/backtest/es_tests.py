"""Expected Shortfall backtests (Acerbi-Szekely 2014).

ES is harder to backtest than VaR, and the reason is worth stating plainly: VaR
is *elicitable* (there is a scoring function it uniquely minimises) and ES is
not. So there is no ES analogue of the clean binomial count test, and every ES
backtest has to compare realised tail losses against predicted tail averages.

Two statistics are computed, both normalised so that **0 means correct and
positive means the model under-predicts tail losses**:

* **Z1** - conditional on the days that breached VaR, is the average realised
  loss equal to the predicted ES? This isolates the shape of the tail from the
  question of how often it is entered.
* **Z2** - unconditional: it penalises a model both for breaching too often and
  for under-predicting the size of breaches, so it is the stricter test.

**On p-values.** Acerbi and Szekely obtain critical values by simulating from
the model's own predictive distribution. Several models in this suite (plain and
age-weighted historical simulation) have no closed-form predictive density, so
that route is not uniformly available. Z1 is instead given a one-sided bootstrap
p-value over the realised breach ratios, which is a valid test *conditional on
the observed set of breach days*, and Z2 is reported as a statistic and read by
sign and magnitude. This is a deliberate, documented limitation rather than an
oversight: the conditional Z1 test and the coverage tests together already
separate the models cleanly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_BOOTSTRAP_DRAWS = 10_000
_BOOTSTRAP_SEED = 20260807


def acerbi_szekely_z1(
    actual: pd.Series,
    var: pd.Series,
    es: pd.Series,
    n_bootstrap: int = _BOOTSTRAP_DRAWS,
    seed: int = _BOOTSTRAP_SEED,
) -> dict[str, float]:
    """AS Test 1: average breach loss versus predicted ES, given a breach.

    ``Z1 = mean(loss_t / ES_t over breach days) - 1``.
    """
    losses, predicted_es = _breach_frame(actual, var, es)
    if losses.size == 0:
        return {"es_z1": np.nan, "es_z1_p": np.nan, "es_z1_n_breaches": 0,
                "es_realised_over_predicted": np.nan}

    ratios = losses / predicted_es
    z1 = float(ratios.mean() - 1.0)

    # One-sided bootstrap: how often would resampled breach days produce a mean
    # ratio at or above the one observed, if the true mean ratio were 1?
    rng = np.random.default_rng(seed)
    centred = ratios - ratios.mean()
    draws = rng.choice(centred, size=(n_bootstrap, ratios.size), replace=True)
    null_statistics = draws.mean(axis=1)
    p_value = float((null_statistics >= z1).mean())

    return {
        "es_z1": z1,
        "es_z1_p": p_value,
        "es_z1_n_breaches": int(ratios.size),
        "es_realised_over_predicted": float(ratios.mean()),
    }


def acerbi_szekely_z2(
    actual: pd.Series,
    var: pd.Series,
    es: pd.Series,
    level: float,
) -> dict[str, float]:
    """AS Test 2: unconditional tail-loss adequacy.

    ``Z2 = sum(loss_t / ES_t over breach days) / (T * (1 - level)) - 1``.

    Because the denominator uses the *expected* number of breaches rather than
    the realised one, a model is penalised for breaching too often even when
    each individual breach is the right size.
    """
    aligned_actual, aligned_var = actual.align(var, join="inner")
    aligned_es = es.reindex(aligned_actual.index)

    total_days = int(len(aligned_actual))
    if total_days == 0:
        return {"es_z2": np.nan}

    breached = aligned_actual < -aligned_var
    losses = (-aligned_actual[breached]).to_numpy()
    predicted_es = aligned_es[breached].to_numpy()

    valid = predicted_es > 0
    contribution = float(np.sum(losses[valid] / predicted_es[valid]))
    expected_breaches = total_days * (1.0 - level)

    return {"es_z2": float(contribution / expected_breaches - 1.0)}


def es_summary(
    actual: pd.Series,
    var: pd.Series,
    es: pd.Series,
    level: float,
) -> dict[str, float]:
    """All ES diagnostics for one model at one confidence level."""
    losses, predicted_es = _breach_frame(actual, var, es)

    summary: dict[str, float] = {
        "mean_predicted_es": float(es.mean()),
        "mean_breach_loss": float(losses.mean()) if losses.size else np.nan,
        "mean_es_on_breach_days": float(predicted_es.mean()) if predicted_es.size else np.nan,
    }
    summary.update(acerbi_szekely_z1(actual, var, es))
    summary.update(acerbi_szekely_z2(actual, var, es, level))
    return summary


def _breach_frame(
    actual: pd.Series,
    var: pd.Series,
    es: pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """Realised losses and predicted ES on the days VaR was breached."""
    aligned_actual, aligned_var = actual.align(var, join="inner")
    aligned_es = es.reindex(aligned_actual.index)

    breached = aligned_actual < -aligned_var
    losses = (-aligned_actual[breached]).to_numpy()
    predicted = aligned_es[breached].to_numpy()

    valid = np.isfinite(predicted) & (predicted > 0)
    return losses[valid], predicted[valid]
