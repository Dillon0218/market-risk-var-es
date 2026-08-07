"""Figures for the backtest report.

Every chart answers one question, and the question is the title. Palette is
colourblind-safe; the failing baseline model is always red and the best model
always blue, so the comparison reads the same way in every figure.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BAD = "#c1362f"
GOOD = "#20638f"
NEUTRAL = "#8d99ae"
ACTUAL = "#c9ced6"
ACCENT = "#d99a2b"

PALETTE = ["#20638f", "#c1362f", "#d99a2b", "#4a7c59", "#8d5b9e",
           "#5b8fa8", "#a8763e", "#6b7280"]

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 160,
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "figure.autolayout": False,
})


def _pct(axis) -> None:
    axis.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")


def plot_var_vs_pnl(
    actual: pd.Series,
    forecasts: pd.DataFrame,
    baseline: str,
    best: str,
    level: float,
    path: Path,
) -> None:
    """Realised P&L against two VaR paths, with breaches marked.

    The visual point: the red line is flat through the crisis because a
    250-day equally-weighted window cannot react, while the blue line rises with
    volatility - and the red dots cluster exactly where the red line failed to.
    """
    tag = f"{int(level * 100)}"
    figure, axes = plt.subplots(2, 1, figsize=(11, 7.2), height_ratios=[2, 1])

    for axis, (start, end, title) in zip(
        axes,
        [(actual.index[0], actual.index[-1], f"Daily P&L against {level:.0%} VaR, full sample"),
         (pd.Timestamp("2020-01-02"), pd.Timestamp("2020-07-31"), "COVID crash, zoomed")],
    ):
        window = actual.loc[start:end]
        axis.plot(window.index, window.values, color=ACTUAL, linewidth=0.6, label="Daily return", zorder=1)

        for key, colour, label in ((baseline, BAD, baseline), (best, GOOD, best)):
            var = -forecasts[(key, f"var_{tag}")].loc[start:end]
            axis.plot(var.index, var.values, color=colour, linewidth=1.2, label=f"{label} VaR", zorder=3)

            breaches = window[window < var.reindex(window.index)]
            axis.scatter(breaches.index, breaches.values, s=14, color=colour,
                         edgecolor="white", linewidth=0.4, zorder=4,
                         label=f"{label} breaches ({len(breaches)})")

        axis.set_title(title, loc="left")
        axis.axhline(0, color="#495057", linewidth=0.5, zorder=2)
        _pct(axis)
        axis.legend(ncol=3, fontsize=7.5, loc="lower left")

    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def plot_exceedance_clustering(
    actual: pd.Series,
    forecasts: pd.DataFrame,
    model_keys: list[str],
    level: float,
    path: Path,
) -> None:
    """When each model's breaches happened.

    Christoffersen's independence test in picture form: vertical stripes mean
    the breaches arrived together, which is the failure mode that a pure count
    test cannot see.
    """
    tag = f"{int(level * 100)}"
    figure, axis = plt.subplots(figsize=(11, 4.4))

    for position, key in enumerate(model_keys):
        var = forecasts[(key, f"var_{tag}")].dropna()
        aligned = actual.reindex(var.index)
        breaches = aligned[aligned < -var]
        axis.scatter(
            breaches.index,
            np.full(len(breaches), position),
            marker="|", s=110, linewidth=1.0,
            color=BAD if key == model_keys[0] else PALETTE[position % len(PALETTE)],
        )

    axis.set_yticks(range(len(model_keys)))
    axis.set_yticklabels(model_keys)
    axis.invert_yaxis()
    axis.set_title(f"{level:.0%} VaR breaches through time - vertical alignment is clustering", loc="left")
    axis.grid(axis="y", alpha=0.15)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def plot_efficiency_frontier(results: pd.DataFrame, level: float, path: Path) -> None:
    """Accuracy against cost.

    The x axis is how much capital the model asks for, the y axis is how close
    its exceedance rate is to target. Bottom-left is the goal: correct coverage
    held cheaply. Models below the target line are dangerous, not efficient.
    """
    subset = results.loc[results["level"] == level]
    target = 1.0 - level

    figure, axis = plt.subplots(figsize=(8, 5.4))
    axis.axhline(target, color="#495057", linestyle="--", linewidth=1.0,
                 label=f"target rate {target:.0%}")

    for position, (_, row) in enumerate(subset.iterrows()):
        passes = row["christoffersen_cc_p"] > 0.05
        colour = GOOD if passes else BAD
        axis.scatter(row["mean_var"], row["observed_rate"], s=90, color=colour,
                     edgecolor="white", linewidth=1.0, zorder=3)
        axis.annotate(row["model"], (row["mean_var"], row["observed_rate"]),
                      textcoords="offset points", xytext=(7, 4), fontsize=8)

    axis.set_xlabel("Mean VaR (capital held)")
    axis.set_ylabel("Observed exceedance rate")
    axis.set_title(
        f"{level:.0%} VaR: coverage against capital cost\n"
        "blue = passes conditional coverage, red = fails",
        loc="left",
    )
    axis.xaxis.set_major_formatter(lambda value, _: f"{value:.2%}")
    axis.yaxis.set_major_formatter(lambda value, _: f"{value:.2%}")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def plot_sensitivity(grid: pd.DataFrame, level: float, path: Path) -> None:
    """Exceedance rate as a function of each hyperparameter.

    Where a line crosses the target band, the model's pass/fail verdict flips on
    a setting that no theory determines. That crossing is the model risk.
    """
    subset = grid.loc[grid["level"] == level]
    families = list(dict.fromkeys(subset["family"]))
    target = 1.0 - level

    figure, axes = plt.subplots(1, len(families), figsize=(3.2 * len(families), 3.8), sharey=True)
    axes = np.atleast_1d(axes)

    for axis, family in zip(axes, families):
        block = subset.loc[subset["family"] == family].sort_values("value")
        colours = [GOOD if passed else BAD for passed in block["passes_kupiec"]]

        axis.plot(range(len(block)), block["observed_rate"], color=NEUTRAL, linewidth=1.2, zorder=2)
        axis.scatter(range(len(block)), block["observed_rate"], color=colours, s=70,
                     edgecolor="white", linewidth=0.8, zorder=3)
        axis.axhline(target, color="#495057", linestyle="--", linewidth=1.0)

        axis.set_xticks(range(len(block)))
        axis.set_xticklabels([f"{v:g}" for v in block["value"]], fontsize=8)
        axis.set_title(f"{family}\n({block['parameter'].iloc[0]})", loc="left", fontsize=9)
        axis.yaxis.set_major_formatter(lambda value, _: f"{value:.1%}")

    axes[0].set_ylabel(f"{level:.0%} exceedance rate")
    figure.suptitle(
        "Same model, same data - only the hyperparameter changes  (blue passes Kupiec, red fails)",
        x=0.01, ha="left", fontsize=10.5, fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def plot_rolling_decomposition(rolling: pd.DataFrame, path: Path) -> None:
    """Sleeve share of tail risk through time.

    The rates line is the story. It is deeply negative through 2010-2013,
    meaning Treasuries paid off on the days the book lost most, oscillates around
    zero through the middle of the sample, and then turns persistently positive
    from 2022 - stocks and bonds falling together removed the hedge.
    """
    figure, axis = plt.subplots(figsize=(11, 5))

    ordered = rolling.reindex(columns=sorted(rolling.columns, key=lambda c: -rolling[c].mean()))
    for position, column in enumerate(ordered.columns):
        emphasise = column == "rates"
        axis.plot(
            ordered.index, ordered[column],
            color=BAD if emphasise else PALETTE[position % len(PALETTE)],
            linewidth=2.2 if emphasise else 1.1,
            zorder=4 if emphasise else 2,
            label=column,
        )

    axis.axhline(0, color="#495057", linewidth=0.8)
    axis.set_title(
        "Share of portfolio tail risk by sleeve, rolling 500 days\n"
        "rates turns persistently positive after 2022 - the diversifier becomes a risk source",
        loc="left",
    )
    _pct(axis)
    axis.legend(ncol=4, fontsize=8)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def plot_procyclicality(
    forecasts: pd.DataFrame,
    model_keys: list[str],
    level: float,
    stressed: float,
    path: Path,
) -> None:
    """Rolling average VaR against the stressed calibration.

    Shows why Basel requires stressed VaR: every model's requirement collapses
    in calm markets, so capital is thinnest just before it is needed.
    """
    tag = f"{int(level * 100)}"
    figure, axis = plt.subplots(figsize=(11, 5))

    for position, key in enumerate(model_keys):
        series = forecasts[(key, f"var_{tag}")].dropna().rolling(250).mean().dropna()
        axis.plot(series.index, series.values, linewidth=1.2,
                  color=PALETTE[position % len(PALETTE)], label=key)

    axis.axhline(stressed, color=BAD, linestyle="--", linewidth=1.4,
                 label=f"stressed VaR ({stressed:.2%})")
    axis.set_title(
        f"250-day average {level:.0%} VaR by model, against the stressed calibration\n"
        "all models release capital in calm markets",
        loc="left",
    )
    _pct(axis)
    axis.yaxis.set_major_formatter(lambda value, _: f"{value:.1%}")
    axis.legend(ncol=3, fontsize=8)
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def plot_regime_heatmap(regime_results: pd.DataFrame, level: float, path: Path) -> None:
    """Exceedance rate by model and regime.

    Aggregate results hide regime failure; this is where the models are scored
    on the periods that decide whether a bank survives.
    """
    subset = regime_results.loc[regime_results["level"] == level]
    pivot = subset.pivot_table(index="model", columns="regime", values="observed_rate", aggfunc="first")
    order = subset.drop_duplicates("regime")
    pivot = pivot[[r for r in order["regime"] if r in pivot.columns]]
    stress_flags = order.set_index("regime")["regime_type"].to_dict()

    figure, axis = plt.subplots(figsize=(12, 4.6))
    target = 1.0 - level
    data = pivot.to_numpy()

    image = axis.imshow(data, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=target * 6)

    axis.set_xticks(range(len(pivot.columns)))
    axis.set_xticklabels(
        [f"{c}*" if stress_flags.get(c) == "stress" else c for c in pivot.columns],
        rotation=35, ha="right", fontsize=8,
    )
    axis.set_yticks(range(len(pivot.index)))
    axis.set_yticklabels(pivot.index, fontsize=8)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            value = data[i, j]
            if np.isfinite(value):
                # RdYlGn_r is dark at BOTH ends (deep green low, deep red high)
                # and pale in the middle, so light text is only legible in the
                # two extremes - not simply above a single threshold.
                dark_cell = value > target * 4.8 or value < target * 0.6
                axis.text(j, i, f"{value:.1%}", ha="center", va="center", fontsize=7,
                          color="white" if dark_cell else "#212529")

    axis.set_title(
        f"{level:.0%} VaR exceedance rate by regime (target {target:.0%}; * = stress period)",
        loc="left",
    )
    figure.colorbar(image, ax=axis, shrink=0.8, label="exceedance rate")
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
