"""Phase 1 entry point: download prices and screen data quality.

    python scripts/run_phase1_download.py
    python scripts/run_phase1_download.py --config portfolio.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import paths
from src.data import download as dl
from src.utils.config import load_config, tickers as config_tickers


def main() -> int:
    parser = argparse.ArgumentParser(description="Download portfolio price history.")
    parser.add_argument("--config", default="portfolio.yaml", help="config file in configs/")
    args = parser.parse_args()

    config = load_config(args.config)
    data_config = config["data"]
    universe = config_tickers(config)

    print(f"[phase1] downloading {len(universe)} tickers: {', '.join(universe)}")
    print(f"[phase1] range {data_config['download_start']} -> {data_config['download_end'] or 'today'}")

    prices = dl.download_prices(
        universe,
        start=data_config["download_start"],
        end=data_config["download_end"],
        price_field=data_config.get("price_field", "close"),
    )

    quality = dl.quality_report(prices, config.get("quality", {}))
    panel = dl.align_panel(prices, data_config["analysis_start"], data_config["analysis_end"])

    max_missing = float(config.get("quality", {}).get("max_missing_fraction", 0.01))
    breaches = quality.loc[quality["missing_fraction"] > max_missing, "ticker"].tolist()

    metadata = {
        "downloaded_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "source": data_config.get("source", "yfinance"),
        "price_field": data_config.get("price_field", "close"),
        "tickers": universe,
        "download_start": data_config["download_start"],
        "download_end": data_config["download_end"],
        "raw_rows": int(len(prices)),
        "raw_first_date": prices.index[0].date().isoformat(),
        "raw_last_date": prices.index[-1].date().isoformat(),
        "analysis_start": data_config["analysis_start"],
        "analysis_end": data_config["analysis_end"],
        "analysis_rows_complete_cases": int(len(panel)),
        "analysis_first_date": panel.index[0].date().isoformat(),
        "analysis_last_date": panel.index[-1].date().isoformat(),
        "missing_fraction_breaches": breaches,
    }

    dl.write_outputs(prices, quality, metadata)

    print("\n[phase1] per-ticker quality screen")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(quality.to_string(index=False))

    dropped = len(prices.loc[panel.index[0] : panel.index[-1]]) - len(panel)
    print(
        f"\n[phase1] raw panel      {len(prices):>5} rows  "
        f"{prices.index[0].date()} -> {prices.index[-1].date()}"
    )
    print(
        f"[phase1] analysis panel {len(panel):>5} rows  "
        f"{panel.index[0].date()} -> {panel.index[-1].date()}  "
        f"({dropped} incomplete rows dropped)"
    )

    flagged = quality.loc[quality["stale_flag"], "ticker"].tolist()
    if flagged:
        print(f"[phase1] WARNING stale-price flag: {flagged}")
    if breaches:
        print(f"[phase1] WARNING missing-data threshold breached: {breaches}")

    print(f"\n[phase1] wrote {paths.PRICES_RAW.relative_to(paths.ROOT)}")
    print(f"[phase1] wrote {paths.QUALITY_REPORT.relative_to(paths.ROOT)}")
    print(f"[phase1] wrote {paths.DOWNLOAD_META.relative_to(paths.ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
