# Phase 4 and E4: one independent simulation block

`Unemployment_Forecast_Benchmark.phase4_sim.measure` computes one block. The
Phase 4 command owns immutable records, the freeze callback, placement and
scheduling. The synthetic module neither launches campaigns nor reads previous
results. A reduced design requires `development=True`; that flag moves **all**
draws, including the source and both system splits, onto a different schedule.
The focused test command below runs only small synthetic development cases.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_phase4_sim*.py
```

## Pairing and chronology

- Blocks 0–19 use base 900000 + 1000 × block (development: 1900000 +
  1000 × block), with E2 role offsets. The seed check covers the prior toy
  ranges, v01 study and rehearsal schedules, and resampling seeds. v02 and
  v03 describe the **same** Phase 4 schedule. It must not be counted as a
  fresh replication of a prior execution of v02. Check external run records
  before launching; the local seed check cannot identify external use.
- Calibration and test each use 12 new systems × 64 origins. Source-only
  training and validation use 2048 and 64 origins. The six paired students
  use the same initialization and replacement batches; keyed hidden-feature
  masks do not consume the minibatch RNG. E3 voting alone reorders members
  by validation RMSE and seed. A single-model comparison always uses the
  first scheduled member.
- All 16 coalitions share the history and each draw's locked masks. Two
  half-steps per month produce all five leads in one rollout. The public
  attribution helpers still default to 1, 6 and 12. The NumPy oracle checks
  the generator against 24 insertion orders. Independent of relabeling,
  every returned port index is physical: port1, port2, port3, null.
- OLS uses six direct regressions with one intercept, 30 history features
  and four known inputs. Input paths are constant within a case, so their
  repeated columns collapse to one copy. Each coalition replaces the six
  past observations with its own first six predictions, and the six past
  input vectors with its own first six inputs, before forecasting months
  7–12. Persistence has zero output attribution.
- The freeze callback must durably record its argument or raise. It receives
  the seed plan, validation ranking, calibration selections, score counts,
  split-conformal radii, dispersion medians, and mask-key templates before
  the first test system is constructed. All key counters are zero-based;
  training cases are replayed from the scheduled batch stream. A null radius
  represents the whole line, never an omitted case.
- The plain six-member interaction hull fixes eligibility. Phase 4 matches
  each reporting policy with magnitude within a system × physical port ×
  lead. E4 pairs each method separately against DE at the smaller proposal
  count. Proposals need at least 90% mass strictly beyond ±0.01; support,
  absolute mean and then origin determine priority. Only after selection
  are labels used to distinguish opposite and immaterial references.

## Record fields

`rows` contains one record per block and lead. `ph` is the plain deep
ensemble (`de`), `hybrid` is DE+MC. `methods` includes single, de, mc and
hybrid, plus mc6 and hybrid6 when at least six draws are available.
Its coverage is **unmatched**. `policies.de` and `policies.hybrid` instead
report the primary **matched** comparison. `ports` in each row contains
separate-calibration counts for the three active ports. No denominator is
invented: undefined quantities are null. Blocks are not pooled here.

| Top-level record | Contents |
| --- | --- |
| frozen, fits, seeds, ols_rank | Pre-test snapshot, loss histories, role seeds and observed rank |
| counts | System × physical port × lead × policy; matched counts, and unmatched E4 counts |
| ports | Block × physical port × lead, including the null, for every policy |
| intervals | System × method × lead × nominal level × raw/split; finite and total support, coverage, width, score, exceptional set counts and rates |
| diagnostics | Per-system driver and lead means of draw summaries (signed mean, absolute quantiles, sign frequencies, variance terms), errors, fine releases and degenerate counts |
| cells | Four high/low combinations per system, method, driver and lead, including empty cells; instability is one minus modal sign probability, with zero a sign category |
| seed_diagnostics | Individual paired seed MAE and output Shapley MAE vectors, ordered 1, 3, 6, 9, 12 |
| example | First test origin of the first system; inputs, observations, controls, oracle channels, method forecasts, bands, hulls and output attribution summaries |
| failures, defects | Failure stage and reason, and maximum numerical defects. No replacement or partial block rows |

`timing` holds non-overlapping wall seconds. `solver_seconds` is a subset
of inference time for the 16-coalition solves, not an additional charge.
`ols_fit_seconds` is included in `timing.ols`. The per-forecast costs divide
joint prediction and attribution time by the number of origins and leads.
For nested methods they allocate the measured family time in proportion to
paths; they are not standalone benchmarks. Training, independent oracle
checks and diagnostic aggregation are separate. Only one system's full
path distributions are needed at a time; no raw MC tensors are serialized.
