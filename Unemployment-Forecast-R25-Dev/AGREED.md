# Agreed

Proof of concept for proposal r25 and experiments protocol v05, built from the development evidence
(operator, 2026-12-18: "si, reverifica con la evidencia de desarrollo de r25").

- Evidence: the development runs 2012–2022 of the declared hybrid and its comparators in
  `datasets/mixed-panel` (workspace commits through 3be0da8), read back by `datasets/mixed-panel/devpoc.py`,
  never rerun. The 2020–21 folds are excluded as in the main development tables.
- Scope: one row per v05 comparison under `Results/significance_dev.json`, with the development reports
  under `Results/tables/`. No target dated 2023 or later is read.
- What this does not establish: any held-out verdict. E10–E15 are scored once on 2023 Q1–2025 Q4 only after the
  operator decides G-EXP-POC on this product.
