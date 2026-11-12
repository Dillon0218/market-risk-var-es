# Market Risk: VaR / Expected Shortfall with Regulatory Backtesting

Eight one-day VaR and Expected Shortfall models built for a $10m multi-asset ETF
book and independently validated over **4,611 trading days (2008-04-09 to
2026-08-06)**, a
sample that contains the GFC, the euro crisis, Volmageddon, the COVID crash, and
the 2022 rate shock.

The project is framed as a **model validation exercise, not a modelling
exercise**. Building a VaR model is a week of work; the harder and more useful
question is whether the number it produces can be relied on — and that is what
is measured here, with Kupiec, Christoffersen, Basel traffic-light, and
Acerbi–Székely tests, plus an explicit quantification of how much of the answer
is a hyperparameter choice rather than a measurement.

## Headline results

99% VaR, 4,611 days, 46 exceedances expected:

| Model | Exceedances | Rate | Kupiec p | Independence p | ES Z1 | Basel red | Verdict |
|---|---|---|---|---|---|---|---|
| **GARCH(1,1)-t FHS** | **58** | 1.26% | **0.090** | 0.006 | **0.026** | **0.0%** | partial |
| Age-weighted HS | 58 | 1.26% | 0.090 | 0.001 | 0.216 | 0.0% | partial |
| Monte Carlo (t₅) | 59 | 1.28% | 0.067 | 0.000 | 0.034 | 0.4% | partial |
| Student-t | 60 | 1.30% | 0.049 | 0.001 | 0.079 | 2.8% | FAIL |
| Historical simulation | 68 | 1.48% | 0.002 | 0.000 | 0.193 | 2.5% | FAIL |
| EWMA-t (λ=0.94) | 77 | 1.67% | 0.000 | 0.002 | 0.145 | 0.4% | FAIL |
| EWMA (λ=0.94) | 84 | 1.82% | 0.000 | 0.005 | 0.226 | 1.4% | FAIL |
| Normal (variance-covariance) | **92** | **2.00%** | 0.000 | 0.000 | 0.393 | **13.9%** | FAIL |

Three findings worth stating plainly:

**1. No model passes conditional coverage at 99%.** GARCH-FHS gets the count
right (Kupiec p = 0.090) but is rejected on independence (p = 0.006) — its
breaches still cluster. At 95% four models pass, GARCH-FHS best (CC p = 0.180).
A negative result, reported as a negative result.

**2. The textbook baseline is dangerous, not merely imprecise.** Normal VaR
breached on 2.00% of days against a 1% target and spent 13.9% of all rolling
250-day windows in the Basel red zone. It is *simultaneously* too conservative
in the body of the distribution and too permissive in the tail — at 99.5% the
empirical loss quantile is 1.44x the normal-implied one, while at 90% it is only
0.78x. Excess kurtosis on this book is **16.1**.

**3. Hyperparameter choice dominates model choice.** Historical simulation with
a 125-day window fails Kupiec at p = 1.9e-9; the identical model with a
1000-day window passes at p = 0.70. Three of four model families flip verdict
on a parameter no theory determines:

| Family | Parameter varied | Exceedance rate range | Verdict flips? |
|---|---|---|---|
| Historical simulation | window 125–1000 | 1.06% – 1.98% | **yes** |
| Age-weighted HS | decay 0.97–0.995 | 0.99% – 1.86% | **yes** |
| Monte Carlo | t df 3–30 | 1.28% – 1.78% | **yes** |
| EWMA | λ 0.90–0.99 | 1.67% – 2.10% | no (all fail) |

The honest output of a VaR exercise is a range, not a point.

## What else the backtest surfaced

**Every model fails in fast crashes.** In the COVID window exceedance rates ran
at 4–11x target (GARCH-FHS 5.3%, normal 10.6%). February 2020 volatility was
low, so every backward-looking calibration entered the crash under-scaled. This
is structural, not a defect of any one model.

**The book's diversification structurally changed.** Euler decomposition of 99%
ES shows 40% of capital in equities carrying **82% of tail risk**, while the
rates sleeve contributes *negatively* — removing it and re-scaling **raises**
portfolio VaR by 45%. But the rolling decomposition shows that hedge
disappearing: the rates sleeve moved from **−25.6%** of tail risk in 2012 to
**+27.0%** by 2024. Limits calibrated on the pre-2022 stock-bond relationship
are measuring a portfolio that no longer exists.

**All models are procyclical.** Each releases 72–82% of its peak capital
requirement in calm markets. Stressed VaR (worst 250-day window, Aug 2008–Aug
2009) is **2.36x** the current-conditions number.

## Figures

| | |
|---|---|
| `fig1_var_vs_pnl.png` | P&L against two VaR paths, with breaches marked; COVID zoom |
| `fig2_exceedance_clustering.png` | Breach timing by model — Christoffersen's test as a picture |
| `fig3_efficiency_frontier.png` | Coverage accuracy against capital cost |
| `fig4_sensitivity.png` | Exceedance rate vs hyperparameter, pass/fail coloured |
| `fig5_rolling_decomposition.png` | Sleeve share of tail risk through time |
| `fig6_procyclicality.png` | Rolling VaR against the stressed calibration |
| `fig7_regime_heatmap.png` | Exceedance rate by model and regime |

## Methods

**Portfolio** — 8 liquid ETFs across equity (SPY, EFA, EEM), rates (IEF, TLT),
credit (LQD, HYG), and commodity (GLD), fixed-weight and rebalanced daily.
Simple returns throughout, since log returns do not aggregate across assets.

**Models** — historical simulation; age-weighted HS (Boudoukh–Richardson–
Whitelaw); parametric normal; parametric Student-t; EWMA (RiskMetrics, λ=0.94)
with normal and t quantiles; GARCH(1,1)-t with filtered historical simulation
innovations; and a multivariate Monte Carlo with EWMA covariance and Student-t
marginals. Every model burns in on 250 days and forecasts from the same start
date, so the comparison is not confounded by different samples. Every forecast
for day *t* uses only data through *t−1*, enforced by the walk-forward engine.

**Tests** — Kupiec POF (unconditional coverage), Christoffersen Markov
independence, conditional coverage, Basel traffic-light zones over rolling
250-day windows, and Acerbi–Székely Z1/Z2 for ES. Results are reported in
aggregate and across ten pre-specified market regimes.

**Known limitation**, stated because it matters: Acerbi–Székely critical values
properly come from each model's own predictive distribution, which historical
simulation does not have in closed form. Z1 is therefore given a one-sided
bootstrap p-value over realised breach ratios — valid conditional on the observed
breach days, but not the full unconditional test. Section 7 of the validation
memo lists the remaining limitations.

## Repository structure

```
src/data/         price download, quality screening, P&L construction
src/models/       VaR/ES model suite + walk-forward engine
src/backtest/     Kupiec, Christoffersen, Basel, Acerbi-Szekely
src/risk/         sensitivity grid, stressed VaR, Euler decomposition
src/reporting/    figures
scripts/          run_phase1..6 entry points
configs/          portfolio, model, and regime configuration
reports/          tables, figures, and the model validation memo
tests/            48 unit tests
```

## How to run

Python 3.10+, then:

```bash
pip install -r requirements.txt
```

```bash
python scripts/run_phase1_download.py       # prices + data quality screen
python scripts/run_phase2_build_pnl.py      # P&L series + stylized facts
python scripts/run_phase3_forecast_var.py   # walk-forward VaR/ES forecasts
python scripts/run_phase4_backtest.py       # coverage, Basel, ES backtests
python scripts/run_phase5_model_risk.py     # sensitivity, stressed VaR, decomposition
python scripts/run_phase6_report.py         # figures
```

Full pipeline runs in about two minutes. Data is downloaded from Yahoo Finance
and not committed; every table in `reports/tables/` rebuilds from scratch.

```bash
python -m pytest tests/ -q
```

## Read this first

**[`reports/model_validation_memo.md`](reports/model_validation_memo.md)** — the
validation memo, structured on SR 26-2 (the 2026 interagency model risk
guidance that replaced SR 11-7): conceptual soundness, outcomes analysis,
model risk quantification, limitations, and seven recommendations.

## Context

Independent project, UCLA Anderson Master of Financial Engineering (2026).
Maintained by Dillon (Tsun-Chun) Chang — [linkedin.com/in/tsun-chun-chang](https://www.linkedin.com/in/tsun-chun-chang/).
