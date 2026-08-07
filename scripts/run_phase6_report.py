"""Phase 6 entry point: generate every figure for the report.

    python scripts/run_phase6_report.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import paths
from src.reporting import figures
from src.utils.config import load_config

BASELINE = "normal_250"
BEST = "garch_fhs"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build report figures.")
    parser.add_argument("--level", type=float, default=0.99)
    args = parser.parse_args()
    level = args.level

    actual = pd.read_parquet(paths.PROCESSED / "portfolio_pnl.parquet")["portfolio_return"]
    forecasts = pd.read_parquet(paths.PROCESSED / "var_forecasts.parquet")
    results = pd.read_csv(paths.TABLES / "phase4_backtest_results.csv")
    regimes = pd.read_csv(paths.TABLES / "phase4_backtest_by_regime.csv")
    grid = pd.read_csv(paths.TABLES / "phase5_sensitivity_grid.csv")
    rolling = pd.read_parquet(paths.PROCESSED / "rolling_component_es.parquet")
    stress = pd.read_csv(paths.TABLES / "phase5_stressed_var.csv").iloc[0]

    model_keys = [entry["key"] for entry in _suite() if entry["key"] in forecasts.columns.levels[0]]

    paths.ensure_dirs()
    outputs = [
        ("fig1_var_vs_pnl.png",
         lambda p: figures.plot_var_vs_pnl(actual, forecasts, BASELINE, BEST, level, p)),
        ("fig2_exceedance_clustering.png",
         lambda p: figures.plot_exceedance_clustering(actual, forecasts, model_keys, level, p)),
        ("fig3_efficiency_frontier.png",
         lambda p: figures.plot_efficiency_frontier(results, level, p)),
        ("fig4_sensitivity.png",
         lambda p: figures.plot_sensitivity(grid, level, p)),
        ("fig5_rolling_decomposition.png",
         lambda p: figures.plot_rolling_decomposition(rolling, p)),
        ("fig6_procyclicality.png",
         lambda p: figures.plot_procyclicality(forecasts, model_keys, level,
                                               float(stress["stressed_var"]), p)),
        ("fig7_regime_heatmap.png",
         lambda p: figures.plot_regime_heatmap(regimes, level, p)),
    ]

    for filename, builder in outputs:
        target = paths.FIGURES / filename
        builder(target)
        print(f"[phase6] wrote {target.relative_to(paths.ROOT)}")

    return 0


def _suite():
    from src.models.registry import SUITE
    return SUITE


if __name__ == "__main__":
    raise SystemExit(main())
