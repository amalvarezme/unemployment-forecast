# Colombian Phase 4 and E4 records

`Unemployment_Forecast_Benchmark.temporal` is a computation adapter. It does not
publish, launch a campaign or alter the original E1 runner. The Phase 4 command
owns enrollment, checkpoint integrity, resources, chronological calibration
and reporting.

## Inputs

Call `windows(panel)` before fitting and freeze `ledger(cases)` with the
canonical `runner.digest`. This separately identifies all 420 origin/lead
pairs, their training-prefix fingerprints, seasonal offsets and targets.
The frozen enrollment manifest covers the source files. Only the 1- and
3-month keys are derived; the longer leads must reproduce the locked index.
The MASE scale is frozen on the first 48 months. `development_case(panel)`
instead stops fitting in December 2012; its last target is December 2013.

`measure(case)` uses the paired development or study budget supplied by the
caller. For a resolved target at index t+h, the first admissible target index
is 12 (zero-based) in **both** modes. The uncentered seasonal correction is
expressed in training standard deviations and is added to the known seasonal
value at prediction. Within a batch the loss averages eligible examples per
lead before averaging over leads. OLS uses an intercept, the same 18 history
entries and two path means; duplication of the latest inputs in training is
intentional. Rank and support are retained with the minimum-norm prediction.
Only historical unemployment and the lead list reach R.

## Coupled paths and diagnostics

The seed fixes initialization; a separate digest of origin and seed fixes
the minibatch stream across targets, arms and training regimes. A training
mask key appends zero-based update and batch slot to `train_key`. At
prediction the zero-based draw is appended to `draw_key`. Identical paths
are solved once. Coalition-major packets share the draw's masks but have
independent convergence decisions, so changing chunk size cannot force one
trajectory onto a different substep grid. The decoder gradient uses the
same hidden masks as the prediction.

For pH, the fixed-energy S/D/L perturbations act on the actual discrete
energy gradient b, which coincides with the midpoint for the identity
quadratic energy used in simulation. In the orthonormal frame of b and its
quarter-turn Qb, a skew shift ωQ is offset by adding
`[[0, ω], [ω, ω²/eps]]` to resistance. This leaves the action of J−R
on b unchanged. With the model's eps-I lower bound the resulting resistance
is positive definite (first minor eps, determinant of the lower bound
eps²). At b=0 the gate shift vanishes. G is unchanged. The signed slopes
are accumulated over accepted steps **before** taking Shapley values.
The `internal` entries retain the signed `family_slopes` (S, D+, D−, L)
and `family_radii` (S, D, L) for each member and draw. This allows replay
at any declared within-family coefficients. The largest of the three
radii gives the union for a draw; the
reported hull spans members and draws, not a confidence interval. A hull
touching zero withholds the fine sign. No observed-data sign is scored as
true or causal.

## Output and cost

- `rows` contains level forecasts, absolute errors and scales. Primary
  forecasts and references use method `de`; E4 extras occur only for
  seasonal correction with decay3. Fewer than six development draws do not
  produce an `mc6` record. Check actual budgets in `members`, `draws`
  and `paths`, not the method name.
- `drivers` uses the training mean, `median_drivers` the training median.
  Member comparisons use each member's mean over masks. Reference flips
  compare matched draws. The zero-input path under the mean reference is
  a negative control, not evidence of stable explanatory value.
- `fits` stores training histories, hashes, solver diagnostics and key
  recipes. `failures` retains failed seeds or references. An incomplete
  ensemble is never averaged; a successful first-seed diagnostic remains
  available, but a later seed cannot replace it.
- `timing` separates training, factual inference, additional coalition
  paths, baselines and scoring in seconds; setup and serialization belong
  to the caller's wall clock. Row `cost_seconds` allocates common neural
  computation once across the originating DE or hybrid predictions. Other
  methods reuse these computations and report incremental scoring time,
  not a stand-alone cost estimate.

The focused checks use single-threaded CPU operations and development seeds:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_phase4_temporal.py
```
