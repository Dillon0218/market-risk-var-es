"""Phase 1: price download and data quality screening.

The download is intentionally "dumb and complete": it pulls the widest date
range in the config for every ticker and stores it untouched. Sample selection,
return construction, and any filtering happen downstream, so changing the
analysis window never requires re-hitting the data vendor.
"""

from __future__ import annotations

import json
import time
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from src import paths

_MAX_ATTEMPTS = 3
_RETRY_SLEEP_SECONDS = 3.0


def download_prices(
    tickers: list[str],
    start: str,
    end: str | None = None,
    price_field: str = "close",
) -> pd.DataFrame:
    """Download adjusted daily prices for ``tickers``.

    Returns a DataFrame indexed by date with one column per ticker, columns in
    the order given. ``auto_adjust=True`` means the close series is adjusted for
    splits and dividends, i.e. a total-return price, which is what a P&L series
    for a held position should be built from.
    """
    frame = _download_batch(tickers, start, end, price_field)

    missing = [t for t in tickers if t not in frame.columns or frame[t].notna().sum() == 0]
    if missing:
        # Batch downloads occasionally drop a ticker; retry those one at a time.
        for ticker in missing:
            single = _download_batch([ticker], start, end, price_field)
            if ticker in single.columns:
                frame[ticker] = single[ticker]

    still_missing = [t for t in tickers if t not in frame.columns or frame[t].notna().sum() == 0]
    if still_missing:
        raise RuntimeError(f"no price data returned for: {still_missing}")

    frame = frame[tickers].sort_index()
    frame.index.name = "date"
    return frame


def _download_batch(
    tickers: list[str],
    start: str,
    end: str | None,
    price_field: str,
) -> pd.DataFrame:
    """One yfinance call, with retries, normalised to a ticker-per-column frame."""
    last_error: Exception | None = None
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            raw = yf.download(
                tickers,
                start=start,
                end=end,
                auto_adjust=True,
                progress=False,
                threads=True,
            )
            if raw is None or raw.empty:
                raise RuntimeError("yfinance returned an empty frame")
            return _extract_field(raw, tickers, price_field)
        except Exception as error:  # noqa: BLE001 - retry on any vendor-side failure
            last_error = error
            if attempt < _MAX_ATTEMPTS:
                time.sleep(_RETRY_SLEEP_SECONDS * attempt)
    raise RuntimeError(f"download failed after {_MAX_ATTEMPTS} attempts: {last_error}")


def _extract_field(raw: pd.DataFrame, tickers: list[str], price_field: str) -> pd.DataFrame:
    """Pull one price field out of a yfinance response.

    yfinance returns a MultiIndex column frame for multiple tickers and a flat
    one for a single ticker; the field name has varied in case across versions.
    """
    if isinstance(raw.columns, pd.MultiIndex):
        level_values = raw.columns.get_level_values(0)
        match = [value for value in level_values.unique() if str(value).lower() == price_field]
        if not match:
            raise KeyError(f"field {price_field!r} not in response fields {list(level_values.unique())}")
        frame = raw[match[0]].copy()
    else:
        match = [column for column in raw.columns if str(column).lower() == price_field]
        if not match:
            raise KeyError(f"field {price_field!r} not in response columns {list(raw.columns)}")
        frame = raw[match].copy()
        frame.columns = tickers[:1]

    frame = frame.dropna(how="all")
    frame.index = pd.to_datetime(frame.index).tz_localize(None)
    return frame


def quality_report(prices: pd.DataFrame, quality_config: dict[str, Any]) -> pd.DataFrame:
    """Per-ticker data quality diagnostics.

    Screens for the failure modes that actually corrupt a VaR backtest: a short
    history that silently truncates the sample, gaps that turn one day's return
    into a multi-day return, stale prices that understate volatility, and
    extreme moves that are usually corporate actions rather than market risk.
    """
    stale_limit = int(quality_config.get("max_consecutive_stale_days", 5))
    extreme_threshold = float(quality_config.get("extreme_move_threshold", 0.20))

    all_days = prices.index
    rows = []
    for ticker in prices.columns:
        series = prices[ticker].dropna()
        if series.empty:
            continue

        # Missing days are counted only inside the ticker's own listed life, so a
        # late inception (HYG in 2007) is reported as a start date, not as gaps.
        listed_days = all_days[(all_days >= series.index[0]) & (all_days <= series.index[-1])]
        n_missing = int(len(listed_days) - len(series))

        log_returns = np.log(series).diff().dropna()
        unchanged = series.diff().eq(0)
        rows.append(
            {
                "ticker": ticker,
                "start": series.index[0].date().isoformat(),
                "end": series.index[-1].date().isoformat(),
                "n_obs": int(len(series)),
                "n_missing_in_life": n_missing,
                "missing_fraction": round(n_missing / max(len(listed_days), 1), 5),
                "max_consecutive_stale": int(_max_run(unchanged)),
                "stale_flag": bool(_max_run(unchanged) > stale_limit),
                "n_extreme_moves": int((log_returns.abs() > extreme_threshold).sum()),
                "worst_day_log_return": round(float(log_returns.min()), 5),
                "best_day_log_return": round(float(log_returns.max()), 5),
                "ann_vol_full_sample": round(float(log_returns.std(ddof=1) * np.sqrt(252)), 5),
            }
        )
    return pd.DataFrame(rows)


def _max_run(flags: pd.Series) -> int:
    """Longest run of consecutive True values."""
    if flags.empty:
        return 0
    values = flags.to_numpy()
    best = current = 0
    for value in values:
        current = current + 1 if value else 0
        best = max(best, current)
    return best


def align_panel(prices: pd.DataFrame, start: str, end: str | None) -> pd.DataFrame:
    """Restrict to the analysis window and to days where every ticker trades.

    A VaR model on a fixed-weight book needs a return for every asset on every
    day; keeping partially-populated rows would silently treat a non-trading
    asset as flat and understate portfolio risk.
    """
    window = prices.loc[pd.Timestamp(start) : pd.Timestamp(end) if end else None]
    complete = window.dropna(how="any")
    return complete


def write_outputs(
    prices: pd.DataFrame,
    quality: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    """Persist raw prices, the quality table, and run metadata."""
    paths.ensure_dirs()
    prices.to_parquet(paths.PRICES_RAW)
    prices.to_csv(paths.PRICES_CSV)
    quality.to_csv(paths.QUALITY_REPORT, index=False)
    with paths.DOWNLOAD_META.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, default=str)


def today_iso() -> str:
    return date.today().isoformat()
