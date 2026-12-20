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

## E17 (protocol v12): exploratory attribution of the forecast trajectories and its local biplot

Exploratory and post-hoc (v12 E17, TA1 and TA2); operator decisions of 2026-12-19: attribute the forecast
trajectory by level and shape ("atribuye la trayectoria pronosticada, nivel y forma"; level = mean of h1..h4, shape =
h4 minus h1); object-to-module map approved ("si, apruebo el mapa e instala umap y sklearn").

- Code: `src/Unemployment_Forecast/attribution.py` (E17 Part A; Ec. 7) reuses `trajectory.py` for E16's 252 held-out
  trajectories, its groups and TR3 status, and reads the stored E14 attributions `Results/runs/<Y>/shapley.npz` at
  each trajectory's row of its own fold file (no recomputation); `src/Unemployment_Forecast/ulbiplot.py` (Part B)
  holds the UMAP-based local biplot (Perez-Rosero et al. 2025, Eqs. 5-7), the economy-block relabelling test and the
  cycle phase on E13's long-term share plane, read through E13's own `datasets/mixed-panel/explain3.py`.
- Checks: efficiency of the level and shape values and the h1 reproduction of E14 within 1e-6 pp; a trajectory that
  breaks one is excluded, and more than one excluded trajectory stops the reading.
- Timing: `attribution probe` times Part A on fold 2023 and Part B for one UMAP seed and writes the schema-1 record
  `Results/e17/timing.json`.
- Report: `attribution report` writes `Results/e17/tables/`, `Results/e17/summary.json`,
  `Results/significance-e17.json`, `Results/illustrative/e17-*` and `Results/figures/e17-*`; dependencies in the
  `e17` optional extra (umap-learn 0.6.1 with `compatibility_layout=True`, scikit-learn 1.10.0).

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
- [x] 11. E17: write the attribution and local-biplot modules and their invariant tests (`tests/test_attribution.py`, `tests/test_ulbiplot.py`).
- [x] 12. E17: timing probe (`Results/e17/timing.json`): 0.09 s for Part A on fold 2023 and 11.2 s for one UMAP seed with its 9,999 relabellings; `remote-parallelism estimate` 136-204 s on the local CPU, placed locally.
- [x] 13. E17: code review (experiments-reviewer): `Results/e17/reviewer_report.md`; one protocol finding (the reason v12 gives for the ten-economy TA1 rule is wrong at nine), kept as declared by the operator on 2026-12-19 and disclosed in the discussion; the code findings fixed (Eq. 6 and Eq. 7 as the authors' LocalBiplot code applies them).
- [x] 14. E17: readings (`attribution report`, 36.7 s local CPU): `Results/e17/summary.json`, `Results/e17/tables/`, `Results/significance-e17.json`, `Results/illustrative/e17-*`, `Results/figures/e17-*`.
- [x] 15. E17: results discussion under v12 (H11 inconclusive, H12 partially supported; contribution type Use-Inspired, re-judged under v12).
