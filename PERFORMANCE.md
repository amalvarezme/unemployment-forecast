# E1 local implementation checks

The baseline is the approved pilot commit `2c35515`. Reuse the previous
latent state energy and quadratic metric only inside a single gradient-free
fixed-point solve. Recompute all differentiable terms, returned-state
diagnostics and balance as before. The two-dimensional quadratic form
uses a matrix product and row sum. Batched port and internal flows use
direct matrix-vector products. No fast math, precision or tolerance change.

Single-thread target-venv CPU comparison, development seed 0, 300 updates.
Elapsed seconds include member training, prediction and attribution. This
is a paired timing check, not an estimate for all origins.

| Colombian terminal origin | Baseline | Current |
| --- | ---: | ---: |
| COL-M 2020-12 | 25.53 | 18.38 |
| four-Q 2020-Q4 | 12.78 | 8.97 |
| six-Q 2018-Q4 | 22.35 | 15.27 |

The per-step gradients, loss histories, final predictions, sigmas,
attributions, traces and solver decisions matched exactly in these checks.
This is not a speed guarantee on other machines. Retain the unchanged
24-hour-class serial calibration separately from wall time under contention.
