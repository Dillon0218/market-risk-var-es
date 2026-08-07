"""Phase 5 entry point: sensitivity, stressed VaR, and risk decomposition.

    python scripts/run_phase5_model_risk.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import paths
from src.risk.decomposition import component_es, component_var, incremental_var, rolling_component_es
from src.risk.sensitivity import procyclicality, sensitivity_grid, stressed_var, summarise_sensitivity
from src.utils.config import load_config, sleeves as config_sleeves, weights as config_weights

PANEL_IN = paths.PROCESSED / "returns_panel.parquet"
PORTFOLIO_IN = paths.PROCESSED / "portfolio_pnl.parquet"
FORECAST_IN = paths.PROCESSED / "var_forecasts.parquet"

GRID_OUT = paths.TABLES / "phase5_sensitivity_grid.csv"
GRID_SUMMARY_OUT = paths.TABLES / "phase5_sensitivity_summary.csv"
STRESS_OUT = paths.TABLES / "phase5_stressed_var.csv"
PROCYCLICALITY_OUT = paths.TABLES / "phase5_procyclicality.csv"
COMPONENT_ES_OUT = paths.TABLES / "phase5_component_es.csv"
COMPONENT_VAR_OUT = paths.TABLES / "phase5_component_var.csv"
INCREMENTAL_OUT = paths.TABLES / "phase5_incremental_var.csv"
ROLLING_OUT = paths.PROCESSED / "rolling_component_es.parquet"


def main() -> int:
    parser = argparse.ArgumentParser(description="Model risk analysis.")
    parser.add_argument("--config", default="portfolio.yaml")
    parser.add_argument("--model-config", default="models.yaml")
    parser.add_argument("--level", type=float, default=0.99)
    args = parser.parse_args()

    portfolio_config = load_config(args.config)
    model_config = load_config(args.model_config)
    weights = config_weights(portfolio_config)
    sleeves = config_sleeves(portfolio_config)
    level = args.level

    asset_returns = pd.read_parquet(PANEL_IN)
    portfolio = pd.read_parquet(PORTFOLIO_IN)["portfolio_return"]
    forecasts = pd.read_parquet(FORECAST_IN)

    paths.ensure_dirs()

    # --- 1. hyperparameter sensitivity -------------------------------------
    print("[phase5] running hyperparameter sensitivity grid...")
    grid = sensitivity_grid(
        portfolio, asset_returns, weights,
        model_config.get("sensitivity", {}), levels=(level,),
    )
    summary = summarise_sensitivity(grid, level=level)
    grid.to_csv(GRID_OUT, index=False)
    summary.to_csv(GRID_SUMMARY_OUT, index=False)
    _print_sensitivity(grid, summary, level)

    # --- 2. stressed VaR and procyclicality --------------------------------
    stress = stressed_var(portfolio, level=level)
    pd.DataFrame([stress]).to_csv(STRESS_OUT, index=False)
    _print_stress(stress)

    procyclical_rows = []
    for key in forecasts.columns.levels[0]:
        series = forecasts[(key, f"var_{int(level * 100)}")].dropna()
        procyclical_rows.append({"model": key, **procyclicality(series)})
    procyclical = pd.DataFrame(procyclical_rows).sort_values("trough_to_peak")
    procyclical.to_csv(PROCYCLICALITY_OUT, index=False)
    _print_procyclicality(procyclical)

    # --- 3. risk decomposition ---------------------------------------------
    components = component_es(asset_returns, portfolio, weights, level=level)
    components["sleeve"] = pd.Series(sleeves).reindex(components.index)
    components.to_csv(COMPONENT_ES_OUT)

    var_components = component_var(asset_returns, portfolio, weights, level=level)
    var_components.to_csv(COMPONENT_VAR_OUT)

    incremental = incremental_var(asset_returns, weights, sleeves, level=level)
    incremental.to_csv(INCREMENTAL_OUT, index=False)

    rolling = rolling_component_es(asset_returns, weights, sleeves, level=level)
    rolling.to_parquet(ROLLING_OUT)

    _print_decomposition(components, var_components, incremental, rolling, level)

    for path in (GRID_OUT, GRID_SUMMARY_OUT, STRESS_OUT, PROCYCLICALITY_OUT,
                 COMPONENT_ES_OUT, COMPONENT_VAR_OUT, INCREMENTAL_OUT):
        print(f"[phase5] wrote {path.relative_to(paths.ROOT)}")
    return 0


def _print_sensitivity(grid: pd.DataFrame, summary: pd.DataFrame, level: float) -> None:
    print(f"\n{'=' * 96}")
    print(f"HYPERPARAMETER SENSITIVITY  -  {level:.0%} VaR exceedance rate (target {1 - level:.2%})")
    print(f"{'=' * 96}")

    for family, block in grid.groupby("family", sort=False):
        print(f"\n  {family}  (varying {block['parameter'].iloc[0]})")
        print(f"  {'setting':>10}{'exceedances':>14}{'rate':>9}{'Kupiec p':>11}{'mean VaR':>11}{'verdict':>10}")
        for _, row in block.iterrows():
            verdict = "pass" if row["passes_kupiec"] else "FAIL"
            print(
                f"  {row['value']:>10}{row['n_exceedances']:>14.0f}{row['observed_rate']:>9.2%}"
                f"{row['kupiec_p']:>11.3f}{row['mean_var']:>11.3%}{verdict:>10}"
            )

    print(f"\n  Model risk attributable to the hyperparameter alone:")
    print(f"  {'family':<22}{'rate range':>18}{'spread (bp)':>13}{'VaR level spread':>19}{'flips verdict':>15}")
    for _, row in summary.iterrows():
        rate_range = f"{row['min_rate']:.2%} - {row['max_rate']:.2%}"
        print(
            f"  {row['family']:<22}{rate_range:>18}{row['rate_spread_bp']:>13.0f}"
            f"{row['var_level_spread_pct']:>18.1%}{'YES' if row['verdict_flips'] else 'no':>15}"
        )


def _print_stress(stress: dict) -> None:
    print(f"\n{'=' * 96}")
    print("STRESSED VaR  (Basel 2.5)")
    print(f"{'=' * 96}")
    print(f"  worst 250-day window   {stress['stress_window_start']} -> {stress['stress_window_end']}")
    print(f"  annualised vol         {stress['stress_window_ann_vol']:.2%} in stress "
          f"vs {stress['current_window_ann_vol']:.2%} in the most recent 250 days")
    print(f"  stressed VaR           {stress['stressed_var']:.3%}")
    print(f"  current VaR            {stress['current_var']:.3%}")
    print(f"  ratio                  {stress['stressed_over_current']:.2f}x")
    print(f"  stressed ES            {stress['stressed_es']:.3%}")
    print(f"  Basel combined         {stress['basel_combined_var']:.3%}  (VaR + stressed VaR)")


def _print_procyclicality(procyclical: pd.DataFrame) -> None:
    print(f"\n{'=' * 96}")
    print("PROCYCLICALITY  -  250-day average VaR, trough relative to peak (higher = more stable)")
    print(f"{'=' * 96}")
    print(f"  {'model':<16}{'peak VaR':>11}{'trough VaR':>13}{'trough/peak':>13}   {'peak date':<12}{'trough date':<12}")
    for _, row in procyclical.iterrows():
        print(
            f"  {row['model']:<16}{row['var_peak']:>11.3%}{row['var_trough']:>13.3%}"
            f"{row['trough_to_peak']:>13.2f}   {row['peak_date']:<12}{row['trough_date']:<12}"
        )


def _print_decomposition(components, var_components, incremental, rolling, level) -> None:
    print(f"\n{'=' * 96}")
    print(f"RISK DECOMPOSITION  -  Euler allocation of {level:.0%} ES")
    print(f"{'=' * 96}")
    display = components.sort_values("contribution_share", ascending=False)
    print(f"  {'asset':<8}{'sleeve':<14}{'weight':>9}{'component ES':>14}{'share of ES':>13}{'diversification':>17}")
    for asset, row in display.iterrows():
        print(
            f"  {asset:<8}{row['sleeve']:<14}{row['weight']:>9.0%}{row['component_es']:>14.3%}"
            f"{row['contribution_share']:>13.1%}{row['diversification_ratio']:>17.2f}"
        )
    print(f"  {'TOTAL':<22}{components['weight'].sum():>9.0%}"
          f"{components['component_es'].sum():>14.3%}{components['contribution_share'].sum():>13.1%}")
    print(f"\n  VaR decomposition sums to {var_components.attrs['sum_check']:.1%} of portfolio VaR "
          f"(exact for ES, approximate for VaR)")

    print(f"\n  Incremental risk - effect of removing a sleeve and re-scaling the rest:")
    print(f"  {'sleeve':<14}{'weight':>9}{'VaR without':>14}{'incremental':>14}{'% of VaR':>11}")
    for _, row in incremental.iterrows():
        print(
            f"  {row['sleeve']:<14}{row['sleeve_weight']:>9.0%}{row['var_without_sleeve']:>14.3%}"
            f"{row['incremental_var']:>14.3%}{row['incremental_var_pct']:>11.1%}"
        )

    if not rolling.empty:
        print(f"\n  Sleeve share of tail risk through time (rolling 500-day window):")
        sample_dates = ["2009-12-31", "2015-12-31", "2019-12-31", "2020-12-31", "2022-12-31", "2025-12-31"]
        snapshot = rolling.reindex(rolling.index[rolling.index.searchsorted(pd.to_datetime(sample_dates)).clip(0, len(rolling) - 1)])
        snapshot = snapshot[~snapshot.index.duplicated()]
        print((snapshot * 100).round(1).to_string())


if __name__ == "__main__":
    raise SystemExit(main())
