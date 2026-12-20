# Agreed

Full experiments of protocol v05 (E10–E15) on proposal r25: the single held-out evaluation of the frozen
pooled seasonal autoregressive-neural hybrid on 2023 Q1–2025 Q4 (operator, 2026-12-18: "si, apruebo el nombre y
el mapa, implementa"; G-EXP-POC approved on Unemployment-Forecast-R25-Dev the same day).

- Code: `src/Unemployment_Forecast/heldout.py` imports the development pipeline `datasets/mixed-panel` unchanged
  (model files pinned to `Results/final0-fullweight/2022/run.json`), raises the target cutoff to 2026 Q1 and
  reads the frozen v05 download `datasets/mixed-panel/raw-v05/`.
- Behaviour check: `Results/replay/2022/` reruns development fold 2022 under the v05 cutoff and compares it with
  the development results (`replay.json`); the one named difference is in `KNOWN_REPLAY_DIFFERENCES`.
- Held-out folds 2023, 2024 and 2025 are built once and scored once, by `heldout run --authorization "<operator
  words>"` only after the operator authorizes the launch; the command refuses when a held-out fold exists.
- Reports: `heldout report` writes `Results/tables/`, `Results/significance.json`, `Results/summary.json`,
  `Results/history.csv`, `Results/figures/` and `Results/illustrative/` by the v05 rules.

## E16 (protocol v10): exploratory whole-trajectory readings

Exploratory and post-hoc (v10 E16, TR1-TR4); operator decisions of 2026-12-19: one fitted model per trajectory, the
fold model whose year holds the origin's first target ("dale A"); the pooled LSTNet refitted on the held-out folds
and the hybrid refitted on development folds 2012-2022, each under the reproduction rule; object-to-module map
approved ("si").

- Code: `src/Unemployment_Forecast/trajectory.py` (E16; Ec. 10, Ec. 11) reuses `heldout.py` and the development
  pipeline unchanged. Held-out hybrid trajectories are read from `Results/runs/<Y>/unrounded.npz` (every horizon,
  seeds 801-803 averaged), so their h1 is the stored E10 cell.
- Refits under the reproduction rule (admitted only when every shared stored cell is reproduced within 0.001 pp,
  otherwise excluded and read as inconclusive): `trajectory refit-dev` (hybrid data start, development folds
  2012-2022, against `datasets/mixed-panel/Results/final/<Y>/predictions.csv`) and `trajectory refit-heldout`
  (pooled LSTNet, local linear, pooled ridges, seasonal naive and persistence on folds 2023-2025, against
  `Results/runs/<Y>/comparators.csv`); records in `Results/e16/refits/`, table `Results/e16/tables/e16-refits.md`.
- Timing: `trajectory probe` times one development and one held-out refit in a scratch directory and writes
  `Results/e16/timing.json`.
- Report: `trajectory report` refuses while a refit has no record and writes `Results/e16/tables/`,
  `Results/e16/summary.json`, `Results/e16/illustrative/`, `Results/e16/figures/` and
  `Results/significance-e16.json` (BH across the E16 family).

## Ladder

- [x] 1. Parameterize the report scripts and the Eurostat snapshot path without changing development output.
- [x] 2. Write the held-out module, its invariant tests and the fold-2022 replay.
- [x] 3. Timing probe (`Results/timing.json`): 4.9-7.4 min on the local CPU with one process per fold, placed locally.
- [x] 4. Code review (experiments-reviewer), operator launch authorization ("si, autorizo el lanzamiento de la corrida retenida"), the single held-out run (2026-12-18, 22:27-22:37 UTC, no fault) and its report.
- [x] 5. Results discussion, contribution type and experiments diagram.
- [x] 6. E16: write the trajectory module and its invariant tests (`tests/test_trajectory.py`).
- [x] 7. E16: timing probe (`Results/e16/timing.json`).
- [ ] 8. E16: refits under the reproduction rule (development folds 2012-2022, held-out folds 2023-2025).
- [ ] 9. E16: readings (`trajectory report`).
- [ ] 10. E16: results discussion under v10.
