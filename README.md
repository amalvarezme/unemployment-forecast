# Hamiltonian-informed unemployment forecasting — r13 proof of concept

Local CPU implementation of proposal r13 and protocol v04 (experiments E5 to E9).
It does **not** authorize a campaign, a remote job or a claim: every record is
development data, and a verdict is only ever the protocol's own rule applied by
`Unemployment_Forecast.evaluation`.

## Objects

| Module | Object | Experiment |
|---|---|---|
| `releases` | quarterly linked release loader, windows, 28 masks | all linked |
| `bottleneck`, `oracle` | sharp circulation interval (Eq. 1-3) and its exact rational oracle | E5 |
| `cayley`, `refinement` | closed-form midpoint response (Eq. 4-5), nested disclosure and direct solve | E6 |
| `encoders`, `joint` | GRU/attention encoders and the joint declaration (Eq. 6-7) | E6, E7 |
| `retraction` | matched-quota retraction counts (Eq. 8, H6) | E7 |
| `evaluation` | date-block bootstrap, one-sided bounds, Holm (Eq. 8) | E7-E9 |
| `accounting` | free, exact and fixed-U linked projections | E8 |
| `monthly` | Colombian monthly benchmark | E9 |
| `baselines` | seasonal persistence, OLS, SARIMA-error regression, v3 comparator | E7-E9 |

Bootstrap repetitions default to 10000 with seed 1732 (protocol v04); proposal
Eq. 8 names 5000 draws. The count is the `reps` parameter.

## Reproduction

Use the target Python 3.14 environment (`.venv`), CPU torch and NumPy.

```sh
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m pytest -q -p no:cacheprovider
```

Tests use seeded synthetic fixtures (`tests/fixtures.py`,
`Unemployment_Forecast_Benchmark/fixtures.py`) and never read the real data. The
pilot steps `e5` to `e9` (`Unemployment_Forecast_Benchmark.runner`) execute
`Unemployment-Forecast/Notebooks/e5.ipynb` to `e9.ipynb` and write
`Unemployment-Forecast/Results/e5` to `e9`. The data paths default to the
workspace `datasets/` folder and can be overridden with
`UNEMPLOYMENT_FORECAST_RELEASES`, `UNEMPLOYMENT_FORECAST_MONTHLY` and
`UNEMPLOYMENT_FORECAST_CONTEXT`. `python -m Unemployment_Forecast_Benchmark.timing`
writes `Unemployment-Forecast/Results/timing.json` (one epoch of one fold per arm).
