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

## Six-hour local decision — 13 December 2026

**Do not schedule all experiments under the six-hour condition.**
These estimates use 12 local workers and the recorded CPU timings in
[runtime-evidence.json](runtime-evidence.json). Both scenarios cover the
same 545 E1 country-origins, three neural arms, six seeds and 300 updates.
Only development seeds were timed.

| Throughput basis | Neural E1 | R references | Synthetic proxy | Subtotal | With 20% margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed-case timing | 188 min | 8 min | 31 min | 226 min | 271 min |
| Paired end-to-end rehearsal | 284 min | 8 min | 31 min | 322 min | 386 min |

Times are rounded independently. The second route includes checkpoint
writing, scoring and reduction; the first measures the parallel training
queue, not those operations. The margin is a planning rule, not a confidence
interval. Neither covers preparation of publication figures, the additional
shear check or the cost of the final cross-experiment inference.

### How to reproduce the arithmetic

- The additive field's matching check is unchanged. Replaying all 36
  pilot country-origin-seed units reduced queue time from 228.21 to
  168.15 seconds. All four JSON tables matched byte for byte. All 108
  member records matched apart from time and identity fields.
- The mixed probe selected six origin-country slots in each of six
  frequency-by-delay strata, ordered by origin, country and track. It
  used the midpoints of six equally spaced bins, shuffled with Python
  random seed 0, development seed equal to task index modulo six. It
  ran the same 300 steps per arm. The R process was timed separately.
- For each design, multiply measured wall seconds by 3,270/36 and by the
  ratio of average per-unit fit cost in the target mix versus the measured
  mix. Use within-stratum mean fit plus prediction time. The paired route
  has a 1:2 primary monthly to quarterly mix. The mixed route gives equal
  weight to each stratum. For R, scale 36 input prefixes to 545, not 3,270.
- Synthetic timing is a proxy only: a v4b.7 development block, a v4b.6
  rotated block, and a development block with both port gains fixed at one
  and linear readouts. Multiply their combined time by 20. Policy selection
  and replay are included in the main block; E3 does not refit the models.
  These development implementations do not replace the independent v01
  seed schedule, joint inference, stress checks and reporting requirements.
- Use the higher estimate to enforce the limit. No partial or remote run
  is authorized by that calculation.

The classical references use the R forecast implementations of
[ETS](https://pkg.robjhyndman.com/forecast/reference/ets.html) and
[automatic ARIMA](https://pkg.robjhyndman.com/forecast/reference/auto.arima.html).
Package versions and archive checksums are in `tools/`.

## Updated decision after the integrated rehearsal

The preceding six-hour assessment is historical. The operator subsequently
raised the local ceiling to seven hours. The integrated development queue
took 175.54 s for the same 36 E1 units as the 168.15 s paired run. We
retained both observations and scaled the paired neural cost by their ratio.
The plan takes the higher cost. It replaces the synthetic proxies with the
measured E2/E3 development block times and charges the three E2 arms
sequentially, including launch overhead, even though they run concurrently.
It includes a separate extrapolation for rendering. See
[the updated plan](local-plan.json) and [timing details](synthetic-timing.json).

This is an admission estimate, not a guarantee: the upper planning value
has about ten minutes of slack. A manual dependence assessment, scientific
interpretation and writing are not timed. No approval follows from the plan.
