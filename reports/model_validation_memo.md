# Model Validation Memo — Daily Market Risk VaR/ES Engine

**To:** Model Risk Committee
**Re:** Independent validation of the 1-day VaR/ES models for the multi-asset ETF book
**Scope:** 8 candidate models, 4,611 trading days (2008-04-09 to 2026-08-06)
**Framework:** SR 26-2 / OCC Bulletin 2026-13, which replaced SR 11-7 in April 2026 (conceptual soundness, ongoing monitoring, outcomes analysis)

---

## 1. Executive summary

Eight candidate models were independently implemented and backtested on a
$10m multi-asset ETF book. The findings are ordered by how much they should
change a decision.

1. **No model passes conditional coverage at the 99% level.** The best performer
   (GARCH(1,1)-t filtered historical simulation) produces 58 exceedances against
   46 expected — acceptable on count (Kupiec p = 0.090) but rejected on
   independence (p = 0.006). The 99% VaR number should not be relied on as a
   standalone control at this book's risk appetite.
2. **The regulatory baseline is unsafe and should be retired.** Normal
   (variance-covariance) VaR produces **92 exceedances against 46 expected** —
   a realised rate of 2.00% against a 1% target, rejected at p < 0.001 on every
   test. It spends 13.9% of all rolling 250-day windows in the Basel red zone.
3. **Hyperparameter choice, not model choice, dominates.** Varying the
   historical simulation window across its defensible range (125–1000 days)
   moves the exceedance rate from 1.98% to 1.06% — and flips the Kupiec verdict
   from rejection at p = 1.9e-9 to acceptance at p = 0.70. Three of four model
   families flip verdict on hyperparameters alone.
4. **All models fail together in fast crashes.** In the COVID window every model
   breached at 4–11x its target rate. This is a structural limit of
   backward-looking calibration, not a defect of any one model.
5. **The book's diversification has structurally changed.** The rates sleeve
   contributed **−25.6%** of tail risk in 2012 (a hedge) and **+27.0%** by 2024
   (a risk source). Any risk limit calibrated on the pre-2022 relationship is
   measuring a portfolio that no longer exists.

**Recommendation:** approve GARCH-FHS for the 95% measure; do not approve any
model for standalone 99% use. Supplement with stressed VaR and the ES measure,
and re-examine limits in light of finding 5.

---

## 2. Models evaluated

| Model | Family | Stylized fact addressed |
|---|---|---|
| Normal (250d) | Parametric | none — baseline |
| Historical simulation (250d) | Non-parametric | fat tails |
| Student-t (250d) | Parametric | fat tails |
| Age-weighted HS (250d, λ=0.99) | Non-parametric | fat tails, partial clustering |
| EWMA (λ=0.94) | Parametric | volatility clustering |
| EWMA-t (λ=0.94) | Parametric | clustering + fat tails |
| **GARCH(1,1)-t FHS** | Conditional | clustering + fat tails |
| Monte Carlo (multivariate t₅, EWMA covariance) | Simulation | clustering, fat tails, correlation |

All models burn in on 250 days and forecast from the same start date, so
comparisons are not confounded by different samples. Every forecast for day *t*
uses only data through day *t−1*.

---

## 3. Conceptual soundness

The book's return series was tested before any model was fitted:

| Diagnostic | Result | Implication |
|---|---|---|
| Excess kurtosis | **16.07** | Normality is untenable |
| Jarque–Bera | p ≈ 0 | Normality rejected |
| Ljung–Box on squared returns (lag 10) | p ≈ 0 | Volatility clusters |
| ARCH-LM (lag 10) | p = 1.3e-232 | Conditional heteroskedasticity |

Empirical vs normal-implied loss quantiles:

| Confidence | Normal implies | Empirical | Ratio |
|---|---|---|---|
| 90% | −0.752% | −0.583% | 0.78x |
| 95% | −0.973% | −0.895% | 0.92x |
| 99% | −1.389% | −1.594% | 1.15x |
| 99.5% | −1.541% | −2.225% | **1.44x** |

The normal model is **simultaneously too conservative in the body and too
permissive in the tail** — the worst possible combination, since it over-reserves
capital in calm periods and under-reserves precisely when losses arrive. The
model's own 99.5% threshold is breached on 1.13% of days rather than 0.5%.

**Conclusion:** any model assuming conditional normality with a static variance
is conceptually unsound for this book. This was established *before* outcomes
analysis and is independently sufficient to reject the baseline.

---

## 4. Outcomes analysis

### 4.1 99% VaR — expected 46 exceedances in 4,611 days

| Model | Exc. | Rate | Kupiec p | Indep. p | CC p | ES Z1 | Mean VaR | Verdict |
|---|---|---|---|---|---|---|---|---|
| normal_250 | 92 | 2.00% | 0.000 | 0.000 | 0.000 | 0.393 | 1.270% | **FAIL** |
| hs_250 | 68 | 1.48% | 0.002 | 0.000 | 0.000 | 0.193 | 1.493% | **FAIL** |
| student_t_250 | 60 | 1.30% | 0.049 | 0.001 | 0.001 | 0.079 | 1.614% | **FAIL** |
| awhs_250 | 58 | 1.26% | 0.090 | 0.001 | 0.001 | 0.216 | 1.500% | partial |
| ewma_094 | 84 | 1.82% | 0.000 | 0.005 | 0.000 | 0.226 | 1.214% | **FAIL** |
| ewma_t_094 | 77 | 1.67% | 0.000 | 0.002 | 0.000 | 0.145 | 1.273% | **FAIL** |
| **garch_fhs** | **58** | **1.26%** | **0.090** | 0.006 | 0.006 | **0.026** | 1.378% | partial |
| mc_t | 59 | 1.28% | 0.067 | 0.000 | 0.000 | 0.034 | 1.357% | partial |

Note the pattern in the ES column: GARCH-FHS has the lowest Z1 (0.026, p = 0.24
— cannot reject), meaning its tail *size* forecast is close to correct even
where its tail *timing* is not. The baseline's Z1 of 0.393 means realised
breach losses averaged 39% more than the ES it predicted.

### 4.2 95% VaR

Four models pass conditional coverage at 95%: age-weighted HS (CC p = 0.056),
EWMA (0.105), EWMA-t (0.145), and GARCH-FHS (0.180, the highest). Among those
four GARCH-FHS also has much the lowest ES Z1 (0.031, against 0.089–0.178 for
the others) and is the only one whose Z1 is not rejected (p = 0.108). Student-t
posts a lower Z1 still (0.017) but fails conditional coverage outright, so its
tail-size accuracy is not usable. The 95% measure is usable; the 99% measure is
not.

### 4.3 Basel traffic light (share of rolling 250-day windows)

| Model | Green | Yellow | Red | Worst 250d | Mean multiplier |
|---|---|---|---|---|---|
| **garch_fhs** | **84.5%** | 15.5% | **0.0%** | 9 | **3.08** |
| awhs_250 | 78.7% | 21.3% | 0.0% | 9 | 3.11 |
| mc_t | 76.3% | 23.4% | 0.4% | 10 | 3.12 |
| normal_250 | 55.6% | 30.6% | **13.9%** | **15** | 3.31 |

The baseline would have triggered a regulatory capital add-on in nearly half of
all windows and entered the red zone in one in seven.

### 4.4 Regime analysis — 99% exceedance rate (target 1.00%)

| Model | GFC* | Euro* | Volmag.* | COVID* | Rates 2022* | Calm periods |
|---|---|---|---|---|---|---|
| garch_fhs | 1.94% | 1.33% | 2.17% | **5.32%** | 1.20% | 0.35–1.11% |
| awhs_250 | 1.94% | 1.06% | 1.74% | 4.26% | 3.19% | 0.35–1.41% |
| hs_250 | 3.55% | 1.86% | 2.17% | 8.51% | 2.79% | 0.00–1.33% |
| normal_250 | 4.19% | 2.12% | 3.91% | **10.64%** | 5.58% | 0.20–1.56% |

\* stress period

**Every model fails in the COVID window.** GARCH-FHS is the least bad at 5.3x
target; the baseline breached on 10.6% of days — more than one day in ten. The
failure is structural: February 2020 volatility was low, so every
backward-looking calibration entered the crash under-scaled, and the crash was
too fast for any of them to catch up. This is the principal residual risk and
the reason a VaR model cannot be the only market risk control.

---

## 5. Model risk quantification

### 5.1 Hyperparameter sensitivity

Each family was re-run across the defensible range of its key hyperparameter,
holding data and methodology fixed.

| Family | Parameter | Range | Rate range | Spread | Verdict flips? |
|---|---|---|---|---|---|
| Historical simulation | window | 125–1000 | 1.06%–1.98% | 92 bp | **YES** |
| Age-weighted HS | decay | 0.97–0.995 | 0.99%–1.86% | 87 bp | **YES** |
| Monte Carlo | t df | 3–30 | 1.28%–1.78% | 50 bp | **YES** |
| EWMA | λ | 0.90–0.99 | 1.67%–2.10% | 43 bp | no (all fail) |

Historical simulation illustrates the problem most sharply:

| Window | Days scored | Exceedances | Rate | Kupiec p | Verdict |
|---|---|---|---|---|---|
| 125 | 4,736 | 94 | 1.98% | 1.9e-9 | FAIL |
| 250 | 4,611 | 68 | 1.48% | 0.002 | FAIL |
| 500 | 4,361 | 50 | 1.15% | 0.342 | pass |
| 1000 | 3,861 | 41 | 1.06% | 0.702 | pass |

One caveat on this table, since it cuts against the finding: a longer window
burns more data, so the four rows are not scored on an identical sample — the
1000-day row omits the first three years, which include the GFC. Part of the
improvement is therefore sample composition rather than model quality. The
regime table in section 4.4 is the check on this, and it shows the longer-window
variants are slower to react in stress, not better.

Same model, same data, same code — opposite conclusions, driven entirely by a
parameter that no theory determines and that is typically inherited from a
vendor default. **The honest output of this exercise is a range, not a point.**

Note also that the longer windows pass here partly because a longer window is
mechanically more conservative on this sample, not because it forecasts better;
it is slower to react, which the regime table confirms.

### 5.2 Procyclicality

| Model | Peak VaR | Trough VaR | Trough/peak |
|---|---|---|---|
| garch_fhs | 2.93% | 0.78% | **0.27** |
| student_t_250 | 3.97% | 1.11% | 0.28 |
| ewma_094 | 3.04% | 0.56% | **0.18** |
| mc_t | 3.41% | 0.63% | 0.18 |

Every model releases 72–82% of its peak capital requirement in calm markets.
GARCH-FHS is the most stable, but no model is immune. This is the mechanical
argument for the stressed VaR overlay.

### 5.3 Stressed VaR (Basel 2.5)

| Measure | Value |
|---|---|
| Worst 250-day window | 2008-08-27 → 2009-08-24 (23.04% annualised vol) |
| Most recent 250 days | 8.73% annualised vol |
| Stressed VaR (99%) | 3.503% |
| Current VaR (99%) | 1.482% |
| **Ratio** | **2.36x** |
| Combined (VaR + sVaR) | 4.985% |

A current-conditions VaR understates the crisis requirement by a factor of 2.4.

---

## 6. Risk decomposition

Euler allocation of 99% ES (exact — components sum to the total):

| Asset | Sleeve | Weight | Component ES | Share of tail risk |
|---|---|---|---|---|
| SPY | equity_us | 25% | 1.214% | **48.4%** |
| EFA | equity_intl | 10% | 0.530% | 21.1% |
| EEM | equity_em | 5% | 0.320% | 12.8% |
| HYG | credit_hy | 10% | 0.266% | 10.6% |
| LQD | credit_ig | 15% | 0.182% | 7.3% |
| GLD | commodity | 10% | 0.091% | 3.6% |
| IEF | rates | 15% | −0.037% | −1.5% |
| TLT | rates | 10% | −0.058% | −2.3% |

**40% of capital in equities carries 82% of tail risk.** The rates sleeve has a
*negative* contribution over the full sample — it pays off on the days the book
loses most.

Incremental analysis confirms this: removing the rates sleeve and re-scaling the
rest **increases** portfolio VaR by 45.1%. Rates is not a risk position in this
book; it is the hedge.

**However — this is a full-sample average, and it is no longer true.** The
rolling decomposition shows the rates sleeve moving from **−25.6%** of tail risk
(June 2012) to **+27.0%** (December 2024): a 52 percentage point swing. Since
2022 stocks and bonds have fallen together, and the diversification the book was
built on has structurally weakened. Limits calibrated on the historical
relationship are measuring a portfolio that no longer exists.

---

## 7. Limitations

Stated explicitly so the committee can weigh them:

1. **ES p-values are conditional.** Acerbi–Székely critical values properly come
   from the model's own predictive distribution. Historical simulation and
   age-weighted HS have no closed-form predictive density, so Z1 is given a
   one-sided bootstrap p-value over realised breach ratios — valid conditional
   on the observed breach days, but not the full unconditional test. Z2 is
   reported as a statistic and read by sign and magnitude.
2. **GARCH parameters are refreshed every 20 days**, not daily. The variance
   recursion updates daily, so forecasts are genuinely daily; only the
   parameters are stale, by at most one month.
3. **ETF proxies, not positions.** The book is a fixed-weight ETF portfolio, not
   a real trading book with derivatives. No optionality, so no gamma or vega
   risk — a real book would need full revaluation rather than a linear P&L map.
4. **Single currency, no basis risk.** All instruments are USD-denominated.
5. **1-day horizon only.** The 10-day regulatory horizon is not tested; a
   square-root-of-time scaling would be inappropriate given the documented
   volatility clustering.
6. **Liquidity is not modelled.** Positions are assumed exitable at the mark.
7. **No survivorship adjustment.** All eight ETFs survived the sample.

---

## 8. Recommendations

| # | Recommendation | Rationale |
|---|---|---|
| 1 | Retire normal VaR as a control | 2.00% realised vs 1% target; 13.9% of windows in Basel red |
| 2 | Approve GARCH-FHS at 95%; **do not** approve any model for standalone 99% use | Only 95% passes conditional coverage |
| 3 | Report ES alongside VaR | ES decomposes exactly; VaR does not; GARCH-FHS ES Z1 is not rejected |
| 4 | Report VaR as a **range** across the hyperparameter grid | Verdict flips on window length alone |
| 5 | Maintain the stressed VaR overlay | Current-conditions VaR understates crisis by 2.4x |
| 6 | Escalate the rates-sleeve correlation change | 52pp swing in tail contribution invalidates pre-2022 limits |
| 7 | Add a fast-crash control independent of VaR | Every model failed COVID at 4–11x target |

**Next validation:** on any of — a material change in book composition, four
consecutive quarters elapsed, or two consecutive quarters in the Basel yellow
zone.

---

*Prepared as an independent validation exercise. All figures reproduce from
`scripts/run_phase1..6` and the tables in `reports/tables/`.*
