"""Model registry: builds the comparison suite from config."""

from __future__ import annotations

from typing import Any

from src.models.garch import GarchModel
from src.models.historical import AgeWeightedHistoricalSimulation, HistoricalSimulation
from src.models.montecarlo import MonteCarloMultivariate
from src.models.parametric import EWMANormal, EWMAStudentT, NormalParametric, StudentTParametric

# Every model in the headline suite, ordered from the naive regulatory baseline
# to the models that address the phase 2 diagnostics. `family` groups them in the
# results tables; `handles` records which stylized fact the model is meant to fix.
#
# Every model burns in on 250 days so that all of them start forecasting on the
# same date and the 2008 crisis sits inside the common evaluation window.
# Longer-window variants are not dropped - they move to the phase 5 sensitivity
# grid, where varying the window is the point rather than a confound.
SUITE: list[dict[str, Any]] = [
    {"key": "normal_250", "family": "parametric", "handles": "-"},
    {"key": "hs_250", "family": "historical", "handles": "fat tails"},
    {"key": "student_t_250", "family": "parametric", "handles": "fat tails"},
    {"key": "awhs_250", "family": "historical", "handles": "fat tails + partial clustering"},
    {"key": "ewma_094", "family": "parametric", "handles": "clustering"},
    {"key": "ewma_t_094", "family": "parametric", "handles": "clustering + fat tails"},
    {"key": "garch_fhs", "family": "garch", "handles": "clustering + fat tails"},
    {"key": "mc_t", "family": "monte_carlo", "handles": "clustering + fat tails + correlation"},
]


def build_model(key: str, config: dict[str, Any], weights: dict[str, float]):
    """Instantiate one model by key."""
    settings = config.get("models", {}).get(key, {})

    if key.startswith("hs_"):
        return HistoricalSimulation(window=settings.get("window", int(key.split("_")[1])))
    if key.startswith("awhs_"):
        return AgeWeightedHistoricalSimulation(
            window=settings.get("window", int(key.split("_")[1])),
            decay=settings.get("decay", 0.99),
        )
    if key.startswith("normal_"):
        return NormalParametric(window=settings.get("window", 250))
    if key.startswith("student_t_"):
        return StudentTParametric(window=settings.get("window", 250))
    if key == "ewma_094":
        return EWMANormal(lam=settings.get("lam", 0.94), window=settings.get("window", 250))
    if key == "ewma_t_094":
        return EWMAStudentT(lam=settings.get("lam", 0.94), window=settings.get("window", 250))
    if key.startswith("garch"):
        return GarchModel(
            window=settings.get("window", 1000),
            min_window=settings.get("min_window", 250),
            refit_every=settings.get("refit_every", 20),
            innovation=settings.get("innovation", "fhs"),
            dist=settings.get("dist", "t"),
        )
    if key.startswith("mc_"):
        return MonteCarloMultivariate(
            weights=weights,
            lam=settings.get("lam", 0.94),
            window=settings.get("window", 250),
            n_sims=settings.get("n_sims", 10_000),
            distribution=settings.get("distribution", "t"),
            df=settings.get("df", 5.0),
            seed=settings.get("seed", 20260807),
        )
    raise KeyError(f"unknown model key: {key}")


def build_suite(config: dict[str, Any], weights: dict[str, float]) -> list[tuple[dict[str, Any], Any]]:
    """Instantiate every model in the headline suite."""
    return [(entry, build_model(entry["key"], config, weights)) for entry in SUITE]
