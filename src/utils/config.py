"""Configuration loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src import paths


def load_config(name: str = "portfolio.yaml") -> dict[str, Any]:
    """Load a YAML config from ``configs/``.

    ``name`` may also be an absolute or relative path to a file elsewhere.
    """
    path = Path(name)
    if not path.is_absolute():
        candidate = paths.CONFIGS / name
        path = candidate if candidate.exists() else path
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def tickers(config: dict[str, Any]) -> list[str]:
    """Portfolio tickers in config order."""
    return [holding["ticker"] for holding in config["portfolio"]["holdings"]]


def weights(config: dict[str, Any]) -> dict[str, float]:
    """Target weight per ticker."""
    return {h["ticker"]: float(h["weight"]) for h in config["portfolio"]["holdings"]}


def sleeves(config: dict[str, Any]) -> dict[str, str]:
    """Sleeve label per ticker."""
    return {h["ticker"]: h["sleeve"] for h in config["portfolio"]["holdings"]}
