# Retrospective unemployment forecasting — r08 pilot

This isolated CPU project rehearses E1 of the retrospective v01 protocol.
It does **not** authorize a campaign, a remote job or a claim about H1.
The comparison uses the two Colombian endpoints of each of COL-M, four-Q
and six-Q: six track/origin cases, not six independent observations.
The quarterly panels overlap. This is neither a complete country panel nor a
real-time evaluation. Never tune on the archived targets.

## Local reproduction

Use the target Python 3.14 environment, CPU torch 2.15.0 and NumPy 2.5.5.
The approved snapshot lives outside this repository; see
[Data](Unemployment-Forecast/Data/README.md). There is no downloader.
Run from the repository root:

```sh
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m pytest -q -p no:cacheprovider
python -B -m Unemployment_Forecast_Benchmark.runner --workers 12 --out /tmp/e1-local-pilot
```

Use a new output directory for an independent run. Repeat a command to
resume the same run. Locking requires Linux. The parent publishes one
checksummed JSON per origin and development seed (0–5); each unit contains
pH, A and B, with 300 Adam updates per successful fit. Inputs, code and
configuration are bound to the manifest. The worker receives training
prefixes, not future labels. Completed failures remain failures: the CLI
returns nonzero and the report keeps them even after a restart. Do not
replace seeds or compare incomplete groups as if they were paired.

## Reading the rehearsal

- The executed verification and pilot notebooks are under
  `Unemployment-Forecast/Notebooks`. Smith runs the local `pilot` step with
  the target interpreter. The report is in `Unemployment-Forecast/Results/e1`.
- `runs/` holds per-member histories, solver diagnostics, energy traces and
  output Shapley terms. The secondary mean-to-median comparison changes
  only the reference for excluded future paths. It does not recover causal
  mechanisms. The two-input map is state-dependent for pH, additive for B;
  this is the post-diagnostic comparator, not the earlier toy model.
- `tables/` holds machine-readable rehearsal checks (forecasts, errors,
  adaptive intervals, sign stability and failures). Member extrema are
  not confidence intervals. The short streams cannot calibrate intervals.
  MASE uses the first prefix's seasonal scale; an undefined scale stays null.
- `summary.json` records coverage of the design, not evidence for H1.
  The Gaussian data and log-scale terms are reported as mean absolute
  magnitudes over completed training histories, with a magnitude share.
  Inference requires continuous monthly support and a defensible dependence
  assessment. Block tests are exercised on synthetic data only.
- Persistence, seasonal persistence and conditional OLS ARX run locally.
  ETS and automatic ARIMA from R forecast are not installed, and optional
  NHITS is not included. Do not present this pilot as the full protocol.

## Timing

Run `python -B -m Unemployment_Forecast_Benchmark.timing` with the environment
above to measure an individual fit for each of pH/A/B at the last origin of
COL-M, four-Q and six-Q, in that order, using development seed 0. The timing
record uses one update as the unit. Extrapolation from the three tracks is
a screening estimate, not a replacement for scenario-specific delay timings.
The local pilot is a repeated workflow check, not a tuning run.
