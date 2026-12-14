# Exploratory inference: Phase 4 and E4

`Unemployment_Forecast_Benchmark.phase4_stats.analyze(real, synthetic, *, dependence_ok=False, repetitions=10000)`
returns JSON-safe tables. It does not fit, calibrate, publish, or alter H1–H3. Pass the real forecast
rows **after** chronological calibration and the synthetic block summaries, not individual
systems, seeds, paths, or cases. The default is descriptive Colombian reporting until a separate
dependence and stability assessment explicitly approves inference. Counts alone never do so.

## Reading the tables

- `metrics` uses levels for Colombia and equal block weights in simulation. RMSE is the
  square root of the average squared error (or squared block RMSE); MASE uses the supplied
  frozen scale and is unavailable with an invalid scale. CRPS is for the raw distribution.
- `margins` compares each fixed pH forecast to **all** relevant controls on common support.
  The 21 Colombian controls are A, B and OLS across both targets and three paths plus
  persistence, seasonal naïve and ARIMA. E4 adds the focal A/B variants. Simulated
  controls are OLS and persistence. The screen is `20 × MAE ≤ 21 × best MAE`, even at zero.
  A gap is pH minus the best control, never a ratio. Partial panels cannot pass.
- `intervals` compares raw and calibrated coverage on identical issued dates. Coverage
  includes empty and whole-line sets; width and score use only finite sets, with their
  own denominators. Empty, unbounded and unsupported rates use all rows. These are not
  tests of calibration benefits. Synthetic interval diagnostics stay in the block reports.
- `selective` gives mean block rates, 95% whole-block intervals, missing-support blocks
  and risk breaches. With counts available, screen rates are exact rational fractions.
  A missing denominator is not zero risk. `descriptive` shows E4 main effects (average
  marginal differences), the interaction (hybrid − DE − MC + single), hybrid − DE,
  and six-path checks. There are no extra tests for these contrasts.
- `pareto` minimizes MAE, output Shapley MAE and cost, maximizing unmatched proposal
  coverage. Colombia uses only MAE and cost: oracle explanation accuracy and eligible sign
  coverage are unobservable. Compare within lead and domain. Costs are the producers'
  amortized allocations, not standalone retraining times. A missing dimension or partial
  panel yields a null frontier flag; no missing cost or coverage is converted to zero.

## Fixed inference slots

`significance` holds 65 Phase 4 rows and `significance_e4` holds ten E4 rows. Each comparison
has an explicit definition and favorable direction. Holm correction is separate by family.
An unavailable slot contributes one to the adjustment only; its reported p-values are null.
The unit is one of the 84 monthly origins (January 2014–December 2020) or one of blocks 0–19.
Duplicate keys, mismatched targets and off-ledger rows are rejected. Reduced resampling
counts are for diagnostics only and cannot establish support.

Colombian differences use the [modified Diebold–Mariano test](https://pkg.robjhyndman.com/forecast/reference/dm.test.html)
with Bartlett weights at lags 1 through h−1, the Harvey–Leybourne–Newbold adjustment,
and two-sided Student tails (83 df). A degenerate variance does not trigger a fallback
to lead one. The 95% percentile interval uses contiguous 12-origin moving blocks,
with 6 and 18 as sensitivity checks. Simulation uses one-sided exact sign tests for
Phase 4 and two-sided for E4, excludes ties only from the sign test, and resamples complete
blocks for median paired effects. The resampling indices are shared across endpoints and
leads within family and domain (Phase 4: 930001/930002; E4: 940001/940002).

`verdicts` lists supported **synthetic** explanation contrasts by lead, plus E4's separate
CRPS and matched-risk decisions. Support requires recorded numerical checks, adjusted
p < 0.05, a wholly favorable interval and the applicable screens. The E4 sign stability
check is required for matched risk. The consensus recovery floor is 50%; separate-port
and hybrid recovery and coverage floors are 10%. Mean selective risk must be strictly
below 10%. Each endpoint retains its own adverse effects, breaches and missing support.
Neither selective support in simulation nor an observed Colombian margin establishes
the accuracy of real economic explanations.

## Reading costs and small groups

On the Colombian frontier, exclude single, MC, MC6 and hybrid6 from both
sides of dominance comparisons. Their time is incremental scoring after the
ensemble fits have been paid for, not a standalone execution. Keep the rows
with a null frontier flag. DE and hybrid use amortized campaign costs.
Synthetic allocations are inference-only. Do not compare costs across domains.

The report exports all system/port/lead counts in system_screens.json, including
matched and unmatched versions. A breach is a per-system flag, not a replacement
for the equal-block verdict. Use the null port for leakage only. No releases
means undefined risk, never a zero. simulation_cells.json marks cells containing
zero spreads explicitly; these are not ordinary low-uncertainty evidence.
The raw simulation cell label includes those cases; exclude flagged cells from
comparisons of ordinary low versus high uncertainty. simulation_intervals.json
preserves the finite and nonfinite denominators separately.
