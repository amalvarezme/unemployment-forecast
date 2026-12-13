# E2 simulation and E3 replay (v01)

From this checkout, set `PYTHONPATH=src` and use this repository's .venv.
A paired **development** check, not the campaign:

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
root=$(mktemp -d)
.venv/bin/python -B -m Unemployment_Forecast_Benchmark.runner --e2 --out "$root" --rehearsal --workers 3
.venv/bin/python -B -m Unemployment_Forecast_Benchmark.runner --e3 --out "$root" --rehearsal
```

Both commands take the **same campaign root**, separate from the approved pilot.
Add `--representative` to both for timing only: one full-size development block
per arm, 6 students × 300 steps, 2,048/64 source origins and 12+12 systems
of 64 origins. The short check uses one update, 64/8 source origins, two
systems per split and four origins. Both use development seeds starting at
160000 and cannot produce a confirmatory decision. Without rehearsal flags
the schedule is the complete design: 20 independent blocks per arm. A
schedule is not launch authorization. Use the approved all-local admission
procedure for production. Parallelism is by block and arm, never policy.

## What is measured

The generator, scalar-only students and reporting sets implement the v4b.6/7
specification used by v01, with the new seed schedule. Source validation
orders all six fits. The physical port-2 rotation and linear/constant-port
control share seed offsets at L + 500, distinct from main. The latter retains
the nonlinear drag and history encoder, but has no trainable decoder or
state-dependent gain. Neither arm enters the ten primary contrasts.

Every game holds history fixed, inverts each origin's label permutation,
and checks 16-coalition results against a separate NumPy generator with
explicit corners and 24 insertion orders. S, D and L contribute alternative
radii, not additive perturbations. At a midpoint z, p = Kz, the added
resistance acts on z as the skew increment because p is perpendicular to z.
For gate sums at most one the worst eigenvalue loss is at most
0.8 (sqrt(13) − 3)/2 < 0.243, below the minimum diagonal 0.4. No alternative
changes the forced port field. Signed interaction and resistance are summed
inside each fit; a zero sign never counts as a correct release.

X is a **reference-only** stress check. For diagonal resistance r1,r2,
rotation rate w and metric M with off-diagonal t, factor the actual
midpoint field B as (J − R) M. With d = (r2 − r1)/2 the skew coefficient
is (w + t d)/(1 − t²). The resistance determinant multiplied by
(1 − t²)² is (r1 r2 + w²)(1 − t²) − (w + t d)². This is concave in
each variable separately. At the corners of r1,r2 in [0.4,0.8],
w in [0.1,0.6], t in [−0.4,0.4], it is at least 0.0768; the first
minor is positive since r1 − |wt| ≥ 0.16. The state-dependent gains and
decoder remain fixed. Project J M z through the actual discrete decoder
gradient, integrate the three numerator coefficients, then compute the
interval using both endpoints and all possible interior extrema. X never
selects or recalibrates a policy.

## Records and recovery

- `e2/manifest.json` binds code, CPU, packages and scale. `e2/frozen/`
  records source rank and choices **before** test generation.
  `e2/runs/` contains seeded task checkpoints, per-fit MSE and validation
  RMSE, solver defects, counts, examples and policy replay inputs.
- `e2/tables/` reports failures, convergence, descriptive stress effects,
  system and block counts, signed-channel error, ambiguity and null checks.
  `e2/illustrative/` contains the first origin for each boundary block.
- `e3/tables/` preserves system and block counts, risk breaches, equal-block
  summaries and decisions. Blind replay verifies the stored unanimous counts.
  `e3/significance.json` is the only ten-slot Holm family (H2 plus nine H3
  groups). Missing contrasts retain a correction slot without an estimated
  p-value. No group passes on missing evidence; zero reports mean undefined
  risk, not safety. Only the sign test excludes ties.
- Each stage writes `timing.json` and `summary.json`. A rerun with matching
  inputs reuses complete E2 tasks, including failed scientific blocks. It
  does not replace failed seeds. Interrupted tasks recompute deterministically
  and must reproduce any existing calibration freeze. Use a fresh root after
  changes to the code or design.

## Review and measurement boundaries

The full-campaign ceiling is seven hours. The coordinator requires the
measured 12/3/1 worker schedule and fresh source and runtime fingerprints.
The administrative approval, the runtime estimate and the scientific
decision are different records. A rehearsal is never confirmatory evidence.

- Keep the v01 H1 significance decision separate. Run the same module
  with `--assess-e1 accepted --reason "..." --out ROOT` only after a
  documented assessment of the consecutive matched monthly loss series
  supports moving-block inference. Use `rejected` otherwise. The operation
  verifies the forecast hash and writes the decision, contrasts, confidence
  set, and block-length sensitivities in `ROOT/e1/dependence.json` and
  `ROOT/e1/significance.json`. Unsupported cases remain inconclusive.
  An existing decision cannot be silently reversed.
- The synthetic ten-slot family is separate from the two H1 tests.
  Coverage, risk and recovery gates use exact ratios of counts within
  each block and equal block weights. Exactly one tenth is admissible
  at the inclusive bounds; undefined rates cannot earn a pass.
- `--render --out ROOT` draws PDFs from saved records with no new fits.
  The examples include both endpoint coalitions, substep trajectories,
  residuals and selected/withheld cases. Source records retain all
  matched histories by seed; `e1/seed-history/` groups mean and SD
  within an origin, not across dates.
- `--ingest --out ROOT` archives a completed, checked campaign under
  `Results/full-v01` without replacing the pilot. Run after rendering
  and the dependence assessment. An incomplete run stays at its source.
  Neither the historical pilot discussion nor its scores are the
  discussion of the complete design.
