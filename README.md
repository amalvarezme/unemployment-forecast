# Retrospective forecasting and selective reporting — protocol v01

The full-v01 worktree implements E1, E2 and E3. The existing
notebooks and Results directory are historical pilot evidence at 2c35515;
do not treat them as outputs of the optimized implementation. Run with
fresh output paths. E2/E3 are not launched by the E1 runner.

## Local run contract

Use the target venv and single-thread library settings below. All commands
are modes of `python -B -m Unemployment_Forecast_Benchmark.runner`.
The old default is still an E1 pilot. No mode sends data to a remote host.

- `--plan-local` checks local costs without running any fits.
- `--all-local --rehearsal --workers 2 --out PATH` runs the short integrated
  development check. Add `--representative` and use 12 workers for the full
  development rehearsal. No development outputs enter a production run.
- `--e2` and `--e3` take the same parent directory, in that order; add the
  same rehearsal flags to both if using development data. [E2/E3 methods](SYNTHETIC.md).
- After launch authorization only, `--all-local --workers 12 --out PATH` is
  the complete CPU sequence. Use a new directory outside the pilot or the
  identical root to resume. Only a measured estimate strictly under seven
  hours passes. The plan is an admission estimate, not a wall-clock guarantee
  or a substitute for human authorization. E1 uses twelve workers, E2 three
  and E3 one. The campaign marker rejects a different scale or code. The
  coordinator owns a separate lock; failed scientific units remain visible
  and do not get a new seed on restart.

The E1 timing basis is the slower mix-adjusted scenario in
`runtime-evidence.json`, including R reference fits. The E2/E3 basis
is one independent full-size development block per arm in
`synthetic-timing.json`. Charge all three E2 workers serially plus
startup overhead and repeat the entire E3 invocation per primary block.
Multiply the combined estimate by 1.20. Timing does not include human
review, subsequent plotting or manuscript preparation. Remeasure if
the machine, major workload or solver changes.

`campaign-summary.json` records execution status, not hypothesis support.
The common output root includes stage directories, convergence records and
the ten-slot synthetic significance table. The raw E1 inputs are retained
only for the boundary examples in `e1/illustrative/forecasts.json`; keep
these local under the input terms. E1 tests need a separate dependence
assessment. Never infer accuracy from an incomplete run.

## E1 execution contract

Use the Python environment below. On Ubuntu 26.04 amd64, run
`sh tools/prepare-forecast.sh` once after creating the isolated venv. It
downloads the pinned archive packages, checks SHA-256 and extracts them
under `.venv/r-local` only. No root installation, login or remote worker
is needed. Rebuild that environment rather than moving the extracted tree.
Use `--plan-e1` to validate the locked manifest and calendar without training:

```sh
PYTHONPATH=src .venv/bin/python -B -m Unemployment_Forecast_Benchmark.runner --plan-e1
```

Only for a separately authorized run: `--e1 --workers 12 --out PATH` selects
all E1 cells. Supply a new directory outside the pilot. This is not the
command for the entire paper. The v01 campaign uses 801–806, 300 updates
and 545 country-origins (206 primary, 196 lag1, 143 lag2). The historical
six-country lag2 calendar has seven dates, below the eight-date floor.
The forecast origin is fixed; training and the entire known input prefix
end one or two native periods earlier for delays. The solver extends each
lead accordingly, including training. The delayed interval streams cannot
update until outcomes enter the available prefix. Each stream and seasonal
scale is specific to its calendar, track and country.

The pinned R forecast 9.0.1 fits ETS and automatic ARIMA by AICc on
observed prefixes only. The R process reads no targets and its outputs
are cached independently of the neural seeds. The deterministic references
include persistence, seasonal persistence and conditional OLS ARX. The
optional NHITS reference is not run. The manifest binds the source hashes,
environment, reference package pins and input revision. A failed neural
fit remains a failure and blocks the affected paired comparison.

The aggregate table first averages origins by native lead, then gives
equal weight to leads and to countries. For delay comparisons use only
the corresponding paired_lag1 and paired_lag2 subsets. Read pre-2020,
since-2020 and nonoverlap separately; the subsets cannot replace primary
evidence. Aggregate n counts horizon cells, not independent observations.
Report failure and support counts beside aggregate errors.

`benchmark.primary_inference(rows)` keeps a complete panel descriptive
until a dependence assessment permits the paired block tests. The explicit
`dependence_ok=True` path requires every primary cell. It uses MCS, paired
moving blocks and Holm with the protocol parameters. A short, gapped or
incomplete comparison cannot pass. No H1 verdict follows from timing tests.

## Historical pilot

It does **not** authorize a campaign, a remote job or a claim about H1.
The comparison uses the two Colombian endpoints of each of COL-M, four-Q
and six-Q: six track/origin cases, not six independent observations.
The quarterly panels overlap. This is neither a complete country panel nor a
real-time evaluation. Never tune on the archived targets.

## Local reproduction

Use the target Python 3.14 environment, CPU torch 2.15.0 and NumPy 2.5.5.
The approved snapshot lives outside this repository; see
[Data](Unemployment-Forecast/Data/README.md). There is no downloader.
Run from the worktree root:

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
  ETS, automatic ARIMA and optional NHITS were not part of that pilot. Do not present this pilot as the full protocol.

## Timing

Run `python -B -m Unemployment_Forecast_Benchmark.timing` with the environment
above to measure an individual fit for each of pH/A/B at the last origin of
COL-M, four-Q and six-Q, in that order, using development seed 0. The timing
record uses one update as the unit. Extrapolation from the three tracks is
a screening estimate, not a replacement for scenario-specific delay timings.
The local pilot is a repeated workflow check, not a tuning run.
