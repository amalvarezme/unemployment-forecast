# Phase 4 and E4 | Local execution and test costs

This worktree adds an exploratory v03 entry point. The previous worktree and all
its campaign data remain separate. **A timing result is not a model result or
permission to launch.** This branch has not run the full study.

Use this worktree's Python 3.14 environment, the locked r08 panel and the
pinned local R distribution described in TEMPORAL.md. Run from the worktree root:

```sh
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -B -m pytest -q -p no:cacheprovider
.venv/bin/python -B -m Unemployment_Forecast_Benchmark.phase4 --help
```

## Development

Use an empty, unique directory outside the product. Profile only on the
December 2012 training prefix and separate simulator development seeds. The
smoke variant (`--quick`) never extrapolates. The longer probe measures eight
Colombian workers on the same development prefix and seven concurrent synthetic
blocks; these are timing repetitions, not independent real observations.

```sh
.venv/bin/python -B -m Unemployment_Forecast_Benchmark.phase4 \
  --profile --workers 8 --sim-workers 7 --chunk 10 --out .implementation/profiles/new-v03
```

The measured runs are under [Results/phase4-profile](Unemployment-Forecast/Results/phase4-profile/).
Use the saved configs rather than assuming the initial and optimized probes used
the same training budget. Both preceded report-only and registry updates.
Their manifests pin the measured sources, not the final documentation revision.
The two stages run sequentially; each projection uses the average measured
worker time by component times the number of whole scheduling waves.

| Probe | Real workers × updates | Synthetic workers × updates | Actual elapsed | Real projection | Simulation projection | Combined |
|---|---:|---:|---:|---:|---:|---:|
| Initial | 8 × 8 | 3 × 30 | 61 s | 112 min | 61 min | 174 min |
| Longer | 8 × 24 | 7 × 60 | 120 s | 121 min | 31 min | 153 min |

The longer run scales 54 fits per origin to 300 updates each and measures all
50 draws for the Colombian focal models. Synthetic work uses six members per
training regime, 64 origins, 2 calibration and 2 test systems, and 10 masks.
Project to 12 systems per split and 50 masks, scaling optimization only by its
update count. Do not charge the same solve twice for the same attribution.
Peak RSS is a process high-water mark on Linux, not the system memory total.
The ±20% band (122–183 min) is a planning scenario, not a confidence interval.
Cold start, retries, final inference, PDF rendering, and manual decisions are
not included. CPU contention, thermal limits and late optimizer iterations may
change these times. External hosts were neither accessed nor measured.

## After separate full-run authorization only

Use the same **new** output root, source, interpreter, chunk size and uncertainty
flag throughout. `--real` and `--synthetic` each require `--confirm-full`;
neither is invoked by development commands. Use `--uncertainty` for E4 from
the start. Without it only plain fits run. Set `--workers 8` for real and
`--workers 7` for synthetic on the measured machine. Verify no previous
campaign already consumed the new block seeds before any launch. Run stages
one at a time. An exclusive directory lock guards writers; replay each command
against its original root to resume. Revalidate hashes before trusting a
checkpoint or prior freeze. A failed scientific fit remains recorded.

`--report --uncertainty --out ROOT` is computation over prior records, not
training. It requires both stages. `--dependence-reason TEXT` is reserved for
an actual external assessment supporting temporal inference; omitting it leaves
Colombian comparisons descriptive. The assessed output is separate. Check
`summary.json`, per-stage failures, 65 + 10 fixed slots, finite-interval
denominators, and guard status before drawing conclusions. In the uncertainty
figures bands are raw 95% quantiles, dotted lines show finite calibrated bounds.
The complete per-system diagnostics, seed histories and first examples are
in the block checkpoints. Outputs are not automatically published or ingested.

See [temporal](TEMPORAL.md), [simulation](SIMULATION_V03.md) and
[inference](INFERENCE_V03.md) for schemas, comparison units and limitations.
