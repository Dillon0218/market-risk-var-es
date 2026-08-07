"""Phase 3 entry point: walk-forward VaR/ES forecasts for the model suite.

    python scripts/run_phase3_forecast_var.py
    python scripts/run_phase3_forecast_var.py --models hs_250 garch_fhs
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import paths
from src.models.registry import SUITE, build_model
from src.utils.config import load_config, weights as config_weights

PANEL_IN = paths.PROCESSED / "returns_panel.parquet"
PORTFOLIO_IN = paths.PROCESSED / "portfolio_pnl.parquet"
FORECAST_OUT = paths.PROCESSED / "var_forecasts.parquet"
DIAGNOSTICS_OUT = paths.PROCESSED / "model_diagnostics.parquet"
COVERAGE_OUT = paths.TABLES / "phase3_forecast_coverage.csv"


def main() -> int:
    parser = argparse.ArgumentParser(description="Produce walk-forward VaR/ES forecasts.")
    parser.add_argument("--config", default="portfolio.yaml")
    parser.add_argument("--model-config", default="models.yaml")
    parser.add_argument("--models", nargs="*", default=None, help="subset of model keys to run")
    args = parser.parse_args()

    portfolio_config = load_config(args.config)
    model_config = load_config(args.model_config)
    levels = tuple(model_config.get("levels", (0.95, 0.99)))
    weights = config_weights(portfolio_config)

    if not PORTFOLIO_IN.exists():
        raise SystemExit("run scripts/run_phase2_build_pnl.py first")

    asset_returns = pd.read_parquet(PANEL_IN)
    portfolio = pd.read_parquet(PORTFOLIO_IN)["portfolio_return"]

    entries = [e for e in SUITE if args.models is None or e["key"] in args.models]
    if not entries:
        raise SystemExit(f"no models matched {args.models}")

    print(f"[phase3] portfolio {len(portfolio)} obs  {portfolio.index[0].date()} -> {portfolio.index[-1].date()}")
    print(f"[phase3] levels {levels}, running {len(entries)} models\n")

    forecasts: dict[str, pd.DataFrame] = {}
    diagnostics: dict[str, pd.Series] = {}
    rows = []

    for entry in entries:
        key = entry["key"]
        model = build_model(key, model_config, weights)
        started = time.perf_counter()
        frame = model.run(portfolio, asset_returns, levels)
        elapsed = time.perf_counter() - started

        forecasts[key] = frame
        rows.append(
            {
                "key": key,
                "model": model.name,
                "family": entry["family"],
                "handles": entry["handles"],
                "n_forecasts": len(frame),
                "first_forecast": frame.index[0].date().isoformat(),
                "last_forecast": frame.index[-1].date().isoformat(),
                "mean_var_95": float(frame["var_95"].mean()),
                "mean_var_99": float(frame["var_99"].mean()),
                "mean_es_99": float(frame["es_99"].mean()),
                "var_99_volatility": float(frame["var_99"].std(ddof=1)),
                "runtime_seconds": round(elapsed, 2),
            }
        )
        print(
            f"  {model.name:<14} {len(frame):>5} forecasts  "
            f"mean VaR99 {frame['var_99'].mean():.3%}  "
            f"({elapsed:.1f}s)"
        )

        for attribute in ("sigma_path", "fitted_df", "correlation_path"):
            series = getattr(model, attribute, None)
            if series is not None:
                diagnostics[f"{key}__{series.name}"] = series

    combined = pd.concat(forecasts, axis=1)
    combined.columns = pd.MultiIndex.from_tuples(combined.columns, names=["model", "measure"])

    paths.ensure_dirs()
    combined.to_parquet(FORECAST_OUT)
    if diagnostics:
        pd.DataFrame(diagnostics).to_parquet(DIAGNOSTICS_OUT)
    coverage = pd.DataFrame(rows)
    coverage.to_csv(COVERAGE_OUT, index=False)

    aligned = combined.dropna(how="any")
    print(f"\n[phase3] common evaluation window: {len(aligned)} days "
          f"{aligned.index[0].date()} -> {aligned.index[-1].date()}")
    print("\n[phase3] mean forecast levels (higher = more conservative)")
    display = coverage[["model", "family", "n_forecasts", "mean_var_95", "mean_var_99", "mean_es_99"]].copy()
    for column in ("mean_var_95", "mean_var_99", "mean_es_99"):
        display[column] = display[column].map("{:.3%}".format)
    print(display.to_string(index=False))

    print(f"\n[phase3] wrote {FORECAST_OUT.relative_to(paths.ROOT)}")
    print(f"[phase3] wrote {COVERAGE_OUT.relative_to(paths.ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
