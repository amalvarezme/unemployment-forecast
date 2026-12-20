# E16 code review (experiments-reviewer, 2026-12-19, commit 98710ea)

No blockers. Persisted by the orchestrator; the reviewer stretch has no write tool.

## Ran

- pytest -q tests/test_trajectory.py: 12 passed
- verify --revision v10: fidelity ok, undeclaredPlacement empty
- read-only probe: h1 within 4.48e-5 pp over 336 cells; 252 trajectories, 28 economies, origins 2022Q4-2024Q4; Europe 171/19, Balkans 27/3, Latin America 54/6

## Confirmed against v10

- trajectory definition fold_of=(o+1)//4
- calibration 2017Q1..(Y-1)Q4 and scale folds 2012-2016, no leakage
- reproduction rule: missing or NaN not admitted
- AllHorizons capture changes no fitted parameter
- conformal rank, n<20 pooled fallback, Bonferroni unbounded below 39
- TR1/TR2 bootstrap seed 0 as E10; row p = max of the two bootstraps equals 'under both'
- significance row names match the protocol

## Findings

| # | Dimension | Severity | Evidence | Failure scenario | Suggested change |
|---|---|---|---|---|---|
| 1 | stats | should-fix | trajectory.py:535-550; uncertainty.py:71 | TR3 uses E11 intervals as built, centred on the stored cell of the target's fold; for 336 of 1008 scored cells that centre is another fold's forecast (mean offset 0.241 pp, max 1.198 pp), so TR3 and TR4 compare bands with different centres; in the probe it changed the Europe reading. | Operator decision through experimental-deliberation: keep as built, or centre E11's half-width on the trajectory forecast; report both if the protocol allows. |
| 2 | stats | should-fix | trajectory.py:561-564, :674, :688; tests :318-319; protocol line 348 | TR4 verdict reads point coverage only; never inconclusive when the group's coverage interval spans 0.85 or 0.95, as the hypothesis matrix requires. | Apply the matrix's inconclusive rule. |
| 3 | stats | should-fix | coverage_interval :527-532 | Balkans economy bootstrap resamples 3 units (10 distinct resamples); its TR3 bound and TR4 interval rest on that. | Report the economy count per group and flag the Balkans intervals. |
| 4 | stats | should-fix | trajectory.py:444; paired.py:28-36 | Quarter bootstrap treats overlapping origins as independent (anti-conservative); block bootstrap and aSPA exist but decide nothing. | State it in the discussion; read the block bound beside the quarter bound. |
| 5 | code/layout | should-fix | trajectory.py:770-776; protocol lines 363, 365 | Figures land in Results/e16/figures and PNG copies in Results/e16/illustrative; protocol declares Results/illustrative/e16-*.png. | Write to the declared path (as E10 does) or amend the protocol. |
| 6 | code | nit | trajectory.py:70, :124 | ARM name hard-coded instead of ns.final.ARM. | Read ns.final.ARM. |
| 7 | code | nit | trajectory.py:238-241, :270-273 | Output folder created before computing; a crashed refit blocks its own rerun (E16_REFIT_EXISTS). | Write to a temporary folder and rename at the end. |
| 8 | stats | nit | trajectory.py:87 | EXCLUDED verdict string is not a discussion verdict value. | Map to inconclusive in discussion.json. |
| 9 | fig | nit | trajectory.py:803-811 | Unbounded Bonferroni band drawn as coverage 1.0 without a mark. | Annotate it. |
| 10 | tests | nit | tests/test_trajectory.py:239-256 | Only the seasonal-ridge capture is tested; LSTNet capture guarded only by the run-time reproduction rule. | Optional test. |
