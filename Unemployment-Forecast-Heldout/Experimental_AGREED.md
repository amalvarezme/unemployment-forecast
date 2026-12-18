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

## Ladder

- [x] 1. Parameterize the report scripts and the Eurostat snapshot path without changing development output.
- [x] 2. Write the held-out module, its invariant tests and the fold-2022 replay.
- [x] 3. Timing probe (`Results/timing.json`): 4.9-7.4 min on the local CPU with one process per fold, placed locally.
- [x] 4. Code review (experiments-reviewer), operator launch authorization ("si, autorizo el lanzamiento de la corrida retenida"), the single held-out run (2026-12-18, 22:27-22:37 UTC, no fault) and its report.
- [x] 5. Results discussion, contribution type and experiments diagram.
