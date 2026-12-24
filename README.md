# Pooled seasonal hybrid forecasting of unemployment in 28 economies

## The reported model: PSANH

PSANH averages, with equal weights, a pooled network and a seasonal
autoregressive model of each economy (the network alone where the latter gives
no forecast). The network joins a linear skip started at a ridge fit, an
LSTNet-style core, a group embedding and seasonal levels started from the
training data; seeds 801-803 are averaged. Folds are cut by the forecast
origin, so no model reads data dated after the quarter it forecasts from.

| Module | What it does | Output under `Unemployment-Forecast-Heldout/Results/` |
|---|---|---|
| `combined.py` | fits PSANH, its network and the pooled comparators on each fold | `e30/` |
| `families.py`, `comparison.py` | gradient boosting, the other forecasters, paired tests and ranks | `e26/`, `e27/` |
| `adopted.py` | intervals, path band, attribution, biplot, episodes, IMF comparison | `e31/` |
| `matched.py` | comparison under one inner choice and the zero-start ablation | `e32/` |
| `by_economy.py` | attribution and deletion ratios by economy | `e32/by_economy.json` |
| `closing.py` | deletion ratios without the average and with every forecaster averaged with SARIMA, the zero-start ablation with 2020 and 2021, the paired tests without Montenegro and the baseline of the attributions | `e32/closing.json`, `e32/closing/` |
| `planes_by_group.py` | phase planes within Europe, the Balkans and Latin America and for each economy alone | `e32/planes_by_group.json` |

Each module prints its commands with `python -m Unemployment_Forecast.<module>`.
The stored outputs can be read and tested as they are. Refitting the held-out
years also needs the experiment plans that `combined.py`, `families.py`,
`adopted.py`, `matched.py` and `closing.py` look for under `experiments/` of the companion
workspace. Those plans are not in either repository; ask the authors for them.
`Unemployment-Forecast-Heldout/paper_figures.py` draws the figures of the paper.
The folders `e21/` to `e25/` hold further readings, among them a version with
GDP growth as an input, which the reported model does not use. The choice of the
configuration on 2012 to 2018 and the reading of 2019 to 2022 are in
`datasets/path-pilot` of the companion workspace repository.

## Earlier evaluation: the network with the highway skip


`Unemployment-Forecast-Heldout/` began as the single held-out
evaluation of the frozen r25 hybrid (highway skip, LSTNet-style core,
country and group embeddings, in-model seasonal term with a data-driven
start) on ILOSTAT unemployment targets from 2023 Q1 to 2025 Q4 for 28
economies, annual folds 2023-2025, seeds 801-803.

- `src/Unemployment_Forecast/heldout.py` runs the evaluation (`replay`,
  `probe`, `run`, `report`, `check`); `tests/test_heldout.py` pins its
  invariants.
- `Unemployment-Forecast-Heldout/Results/` holds every fold's predictions
  (rounded and unrounded), per-epoch losses, per-seed checkpoints, the
  significance tables (`significance.json`, `significance_no_claim.json`),
  the E10-E15 tables and figures, `manifest.json` (download hashes, code
  commits, authorization) and `discussion.json`.
- The model, the panel builder and the comparators live in the companion
  workspace repository, folder `datasets/mixed-panel`
  (https://github.com/amalvarezme/hamiltonianEconomia, branch
  `main`), which also holds the frozen data download
  (`raw-v05/`, ILOSTAT and Eurostat, with its manifest of hashes). Clone it
  and place this repository at `implementations/unemployment-forecast`.

```sh
export PYTHONPATH=src
.venv/bin/python -m Unemployment_Forecast.heldout check    # code and inputs frozen
.venv/bin/python -m Unemployment_Forecast.heldout replay <out>   # fold 2022 reproduces development
.venv/bin/python -m Unemployment_Forecast.heldout report   # tables and figures from the stored run
```

Exploratory, post-hoc readings of protocol v14 (E18 errors by economy and in
persons, E19 turbulent episodes, E20 IMF projections) are in
`Results/e18/`, `e19/` and `e20/`; `python -m Unemployment_Forecast.readings --help`
lists the commands.

Data sources: ILOSTAT (CC BY 4.0) and Eurostat (reuse authorised under the
Eurostat copyright notice).

## Earlier stage: r13 proof of concept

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

## E21-E25: GDP growth as an input (protocol v16)

`gdp_input` adds the input, `gdp_runs` fits, `gdp_readings` scores. In the E22 and E23 tables a comparator that
receives GDP growth says so; the pooled LSTNet and both ridges also appear without it. Gated commands refuse until protocol v16 exists.
With `PYTHONPATH=src` and one thread per process, from the repository root:

```sh
python -m Unemployment_Forecast.gdp_runs check-nogdp "$(mktemp -d)/f2023"   # fold 2023 without GDP, stored run
python -m Unemployment_Forecast.gdp_runs check-pilot "$(mktemp -d)/f2022"   # one development fold, pilot arm B
python -m Unemployment_Forecast.gdp_runs download                           # once
python -m Unemployment_Forecast.gdp_runs run --jobs 16                      # every fit
python -m Unemployment_Forecast.gdp_runs moves                              # new download against arm B
python -m Unemployment_Forecast.gdp_readings e21                            # first, written once
python -m Unemployment_Forecast.gdp_readings e22                            # then e23, e24, e25
python -m Unemployment_Forecast.gdp_readings e23-tables                     # E23's tables from stored files, no fit
```
