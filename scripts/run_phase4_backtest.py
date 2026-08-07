"""Phase 4 entry point: coverage, independence, Basel, and ES backtests.

    python scripts/run_phase4_backtest.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import paths
from src.backtest.runner import backtest_by_regime, backtest_suite, rank_models
from src.models.registry import SUITE
from src.utils.config import load_config

FORECAST_IN = paths.PROCESSED / "var_forecasts.parquet"
PORTFOLIO_IN = paths.PROCESSED / "portfolio_pnl.parquet"
RESULTS_OUT = paths.TABLES / "phase4_backtest_results.csv"
REGIME_OUT = paths.TABLES / "phase4_backtest_by_regime.csv"
RANKING_OUT = paths.TABLES / "phase4_model_ranking.csv"


def main() -> int:
    parser = argparse.ArgumentParser(description="Backtest the VaR/ES model suite.")
    parser.add_argument("--model-config", default="models.yaml")
    parser.add_argument("--regime-config", default="regimes.yaml")
    args = parser.parse_args()

    if not FORECAST_IN.exists():
        raise SystemExit("run scripts/run_phase3_forecast_var.py first")

    model_config = load_config(args.model_config)
    regimes = load_config(args.regime_config)["regimes"]
    levels = tuple(model_config.get("levels", (0.95, 0.99)))

    forecasts = pd.read_parquet(FORECAST_IN)
    actual = pd.read_parquet(PORTFOLIO_IN)["portfolio_return"]
    order = [entry["key"] for entry in SUITE if entry["key"] in forecasts.columns.levels[0]]
    names = {entry["key"]: entry for entry in SUITE}

    results = backtest_suite(actual, forecasts, levels, model_keys=order)
    regime_results = backtest_by_regime(actual, forecasts, levels, regimes, model_keys=order)

    paths.ensure_dirs()
    results.to_csv(RESULTS_OUT, index=False)
    regime_results.to_csv(REGIME_OUT, index=False)

    rankings = pd.concat([rank_models(results, level) for level in levels], ignore_index=True)
    rankings.to_csv(RANKING_OUT, index=False)

    common_days = int(results["n"].iloc[0])
    print(f"[phase4] backtesting {len(order)} models on {common_days} common days\n")

    for level in levels:
        _print_level(results, level, names)

    _print_regimes(regime_results, level=0.99)

    print(f"\n[phase4] wrote {RESULTS_OUT.relative_to(paths.ROOT)}")
    print(f"[phase4] wrote {REGIME_OUT.relative_to(paths.ROOT)}")
    print(f"[phase4] wrote {RANKING_OUT.relative_to(paths.ROOT)}")
    return 0


def _verdict(row) -> str:
    if row["christoffersen_cc_p"] > 0.05:
        return "PASS"
    if row["kupiec_p"] > 0.05 or row["christoffersen_ind_p"] > 0.05:
        return "partial"
    return "FAIL"


def _print_level(results: pd.DataFrame, level: float, names: dict) -> None:
    subset = results.loc[results["level"] == level].copy()
    expected = subset["expected_exceedances"].iloc[0]

    print(f"{'=' * 108}")
    print(f"{level:.0%} VaR  -  expected exceedances: {expected:.0f}")
    print(f"{'=' * 108}")
    header = (
        f"{'model':<16}{'exc':>6}{'rate':>8}{'Kupiec p':>11}{'Indep p':>10}"
        f"{'CC p':>9}{'ES Z1':>9}{'Z1 p':>8}{'mean VaR':>10}{'verdict':>10}"
    )
    print(header)
    print("-" * 108)

    for _, row in subset.iterrows():
        label = names.get(row["model"], {}).get("key", row["model"])
        print(
            f"{label:<16}{row['n_exceedances']:>6.0f}{row['observed_rate']:>8.2%}"
            f"{row['kupiec_p']:>11.3f}{row['christoffersen_ind_p']:>10.3f}"
            f"{row['christoffersen_cc_p']:>9.3f}{row['es_z1']:>9.3f}"
            f"{row['es_z1_p']:>8.3f}{row['mean_var']:>10.3%}{_verdict(row):>10}"
        )

    if level >= 0.99 and "basel_red_share" in subset.columns:
        print(f"\n  Basel traffic light (share of rolling 250-day windows)")
        print(f"  {'model':<16}{'green':>9}{'yellow':>9}{'red':>9}{'worst 250d':>13}{'mean mult':>12}")
        for _, row in subset.iterrows():
            print(
                f"  {row['model']:<16}{row['basel_green_share']:>9.1%}"
                f"{row['basel_yellow_share']:>9.1%}{row['basel_red_share']:>9.1%}"
                f"{row['basel_max_250d_exceedances']:>13.0f}{row['basel_mean_multiplier']:>12.2f}"
            )
    print()


def _print_regimes(regime_results: pd.DataFrame, level: float) -> None:
    subset = regime_results.loc[regime_results["level"] == level]
    if subset.empty:
        return

    pivot = subset.pivot_table(
        index="model", columns="regime", values="observed_rate", aggfunc="first"
    )
    regime_order = subset.drop_duplicates("regime").set_index("regime")
    pivot = pivot[[r for r in regime_order.index if r in pivot.columns]]

    print(f"{'=' * 108}")
    print(f"{level:.0%} VaR exceedance rate by regime  (target 1.00%; stress periods marked *)")
    print(f"{'=' * 108}")

    labels = {
        name: f"{name}*" if regime_order.loc[name, "regime_type"] == "stress" else name
        for name in pivot.columns
    }
    display = (pivot * 100).round(2)
    display.columns = [labels[c][:13] for c in pivot.columns]
    print(display.to_string())


if __name__ == "__main__":
    raise SystemExit(main())
