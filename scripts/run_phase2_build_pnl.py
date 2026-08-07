"""Phase 2 entry point: build the portfolio P&L series and stylized-fact tables.

    python scripts/run_phase2_build_pnl.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import paths
from src.data import returns as ret
from src.data.download import align_panel
from src.utils.config import load_config, sleeves as config_sleeves, weights as config_weights

PANEL_OUT = paths.PROCESSED / "returns_panel.parquet"
PORTFOLIO_OUT = paths.PROCESSED / "portfolio_pnl.parquet"
STYLIZED_OUT = paths.TABLES / "phase2_stylized_facts.csv"
TAILS_OUT = paths.TABLES / "phase2_tail_comparison.csv"
SLEEVE_OUT = paths.TABLES / "phase2_sleeve_summary.csv"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build portfolio P&L and diagnostics.")
    parser.add_argument("--config", default="portfolio.yaml")
    parser.add_argument("--lags", type=int, default=10, help="lag order for Ljung-Box / ARCH-LM")
    args = parser.parse_args()

    config = load_config(args.config)
    if not paths.PRICES_RAW.exists():
        raise SystemExit("data/raw/prices.parquet not found - run scripts/run_phase1_download.py first")

    prices = pd.read_parquet(paths.PRICES_RAW)
    panel = align_panel(prices, config["data"]["analysis_start"], config["data"]["analysis_end"])

    weights = config_weights(config)
    sleeves = config_sleeves(config)
    notional = float(config["portfolio"]["notional"])

    asset_ret = ret.asset_returns(panel)
    fixed = ret.fixed_weight_returns(asset_ret, weights)
    drifting = ret.drifting_weight_returns(asset_ret, weights)
    pnl = ret.build_pnl(fixed, notional)
    sleeve_contrib = ret.sleeve_returns(asset_ret, weights, sleeves)
    drawdown = ret.drawdown_series(fixed)

    portfolio = pd.concat([fixed, drifting, pnl, drawdown], axis=1)

    # Diagnostics on the primary series, plus each asset for context.
    facts = {"PORTFOLIO": ret.stylized_facts(fixed, lags=args.lags)}
    for ticker in asset_ret.columns:
        facts[ticker] = ret.stylized_facts(asset_ret[ticker], lags=args.lags)
    facts_frame = pd.DataFrame(facts).T.rename_axis("series").reset_index()

    tails = ret.tail_comparison(fixed)

    sleeve_summary = pd.DataFrame(
        {
            "weight": pd.Series(weights).groupby(pd.Series(sleeves)).sum(),
            "vol_annualized": sleeve_contrib.std(ddof=1) * (252**0.5),
            "contribution_to_portfolio_var": sleeve_contrib.apply(
                lambda column: column.cov(fixed) / fixed.var()
            ),
        }
    ).rename_axis("sleeve").reset_index()

    paths.ensure_dirs()
    asset_ret.to_parquet(PANEL_OUT)
    portfolio.to_parquet(PORTFOLIO_OUT)
    facts_frame.to_csv(STYLIZED_OUT, index=False)
    tails.to_csv(TAILS_OUT, index=False)
    sleeve_summary.to_csv(SLEEVE_OUT, index=False)

    _print_report(fixed, drifting, pnl, facts_frame, tails, sleeve_summary, drawdown, notional, args.lags)

    print(f"\n[phase2] wrote {PANEL_OUT.relative_to(paths.ROOT)}")
    print(f"[phase2] wrote {PORTFOLIO_OUT.relative_to(paths.ROOT)}")
    print(f"[phase2] wrote {STYLIZED_OUT.relative_to(paths.ROOT)}")
    print(f"[phase2] wrote {TAILS_OUT.relative_to(paths.ROOT)}")
    print(f"[phase2] wrote {SLEEVE_OUT.relative_to(paths.ROOT)}")
    return 0


def _print_report(fixed, drifting, pnl, facts, tails, sleeves, drawdown, notional, lags) -> None:
    print(f"[phase2] {len(fixed)} daily observations  {fixed.index[0].date()} -> {fixed.index[-1].date()}")
    print(f"[phase2] notional ${notional:,.0f}")

    portfolio_facts = facts.loc[facts["series"] == "PORTFOLIO"].iloc[0]
    print("\n[phase2] portfolio return distribution")
    print(f"  annualised vol      {portfolio_facts['vol_annualized']:>10.2%}")
    print(f"  skewness            {portfolio_facts['skewness']:>10.3f}")
    print(f"  excess kurtosis     {portfolio_facts['excess_kurtosis']:>10.3f}")
    print(f"  worst day           {portfolio_facts['min']:>10.2%}   (${portfolio_facts['min'] * notional:,.0f})")
    print(f"  best day            {portfolio_facts['max']:>10.2%}")
    print(f"  max drawdown        {drawdown.min():>10.2%}")

    print("\n[phase2] tests for the modelling assumptions")
    jb_verdict = "REJECT normality" if portfolio_facts["jarque_bera_p"] < 0.01 else "cannot reject normality"
    lb_r = portfolio_facts[f"ljung_box_returns_lag{lags}_p"]
    lb_s = portfolio_facts[f"ljung_box_squared_lag{lags}_p"]
    arch_p = portfolio_facts[f"arch_lm_lag{lags}_p"]
    print(f"  Jarque-Bera            p = {portfolio_facts['jarque_bera_p']:.3g}  -> {jb_verdict}")
    print(f"  Ljung-Box  returns^1   p = {lb_r:.3g}  -> {'serial correlation in the mean' if lb_r < 0.01 else 'no mean predictability'}")
    print(f"  Ljung-Box  returns^2   p = {lb_s:.3g}  -> {'VOLATILITY CLUSTERING' if lb_s < 0.01 else 'no clustering'}")
    print(f"  ARCH-LM    lag {lags:<2}      p = {arch_p:.3g}  -> {'conditional heteroskedasticity' if arch_p < 0.01 else 'homoskedastic'}")

    print("\n[phase2] empirical vs normal loss quantiles (daily)")
    display = tails.copy()
    display["confidence"] = display["confidence"].map("{:.1%}".format)
    for column in ("empirical_quantile", "normal_quantile"):
        display[column] = display[column].map("{:.3%}".format)
    display["empirical_over_normal"] = display["empirical_over_normal"].map("{:.2f}x".format)
    for column in ("empirical_exceedance_rate", "expected_exceedance_rate"):
        display[column] = display[column].map("{:.2%}".format)
    print(display.to_string(index=False))

    print("\n[phase2] sleeve risk contribution")
    sleeve_display = sleeves.copy()
    sleeve_display["weight"] = sleeve_display["weight"].map("{:.0%}".format)
    sleeve_display["vol_annualized"] = sleeve_display["vol_annualized"].map("{:.2%}".format)
    sleeve_display["contribution_to_portfolio_var"] = sleeve_display["contribution_to_portfolio_var"].map("{:.1%}".format)
    print(sleeve_display.to_string(index=False))

    difference = (fixed - drifting).abs()
    print(f"\n[phase2] fixed vs drifting weights: mean |diff| {difference.mean():.3e}, max {difference.max():.3e}")


if __name__ == "__main__":
    raise SystemExit(main())
