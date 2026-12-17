"""The design-power check of protocol v04, which feeds the verdict gate.

v04 "Data lock": "Before the first target, evaluate design power at the planned
length using development date blocks, freeze the assumptions and publish a
precision budget. Require at least 80% simulated power under the specified
design alternatives or return inconclusive for the affected inferential claim."
The planned lengths are "the first 24 consecutive quarterly target dates after
lock and the first 72 consecutive national monthly target dates".

v04 "Inference": "Estimate precision from training and validation dates only.
Simulate power for a two-percentage-point smaller retraction risk, a
five-percentage-point smaller violation rate and zero excess MAE against the
margin; if the development design lacks enough eligible dates for the
calculation, withhold confirmation. For each of 2000 simulated trials with
generator seed 43001, sample blocks from the joint panel of development loss
differences, counts and availability, preserving the seasonal clock. Center the
simulated effect contrasts at these alternatives; flag unattainable binary-rate
shifts instead of clipping them to an easier effect. Use independent resampling
indices in the inner bootstrap. Run the full precision study only after a
separate cost check; a pilot may verify the implementation on a small
deterministic subset, never estimate power from that subset. Use the same
multiplicity and coverage rules in the power study."

Every comparison of a family is simulated on the same sampled dates (the joint
panel), Holm is applied across the family in each trial, and a trial counts as
a success only when `evaluation.verdict` would return supported (adjusted
rejection, upper bound below the boundary, six complete blocks, at most 5%
undefined replicates) and, for a rate, quotas are nonempty on at least half
the sampled dates. Reading choices recorded here, not decided by the protocol:
the planned calendar starts at season 0 (Q1 or January), and "enough eligible
dates" means at least `evaluation.MIN_BLOCKS` complete blocks of development
dates, the same floor the primary inference uses.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from Unemployment_Forecast import evaluation

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v04.md",
    "sections": ["E7", "E8", "E9"],
    "experiments": ["E7", "E8", "E9"],
    "invariants": ["resampling_preserves_the_seasonal_clock", "unattainable_rate_shift_is_flagged_not_clipped",
                   "a_pilot_subset_never_estimates_power"],
}

TRIALS = 2000
SEED = 43001
TARGET = 0.80
PLANNED = {"quarterly": 24, "monthly": 72}
ALTERNATIVES = {"retraction_risk": -0.02, "violation": -0.05, "mae_excess": 0.0}


def clock_blocks(seasons, planned, block, period, rng, season0=0):
    """Indices of `planned` development dates in contiguous circular blocks whose seasons follow the clock."""
    seasons = np.asarray(seasons)
    n, out, pos = len(seasons), [], 0
    while pos < planned:
        candidates = np.flatnonzero(seasons == (season0 + pos) % period)
        start = int(rng.choice(candidates))
        out.extend((start + k) % n for k in range(block))
        pos += block
    return np.asarray(out[:planned])


def _base(spec, **design):
    return dict(kind=spec["kind"], alternative=spec["alternative"], boundary=spec["boundary"], target=TARGET,
                **design)


def family(specs, *, seasons, planned, block, period, trials=TRIALS, seed=SEED, reps=evaluation.REPETITIONS,
           alpha=evaluation.ALPHA, estimate=True, season0=0, family_size=None):
    """Simulated power of one declared family; returns name -> result with its status.

    A spec is `kind="mean"` with per-date development `differences` (NaN where
    unavailable) and an optional `baseline` rate for a binary-rate shift, or
    `kind="rate"` with per-date `quota` and comparator retractions `old`. Status
    is `passed` (power at least 0.80), `failed`, `withheld` (too few development
    dates), `unattainable` (a binary-rate shift below zero) or
    `implementation-check` (`estimate=False`: a pilot subset, never a power).
    `family_size` larger than `specs` pads Holm with p = 1 for the declared
    comparisons simulated on another calendar, which is conservative.
    """
    seasons = np.asarray(seasons)
    n = len(seasons)
    design = dict(trials=trials, seed=seed, reps=reps, planned=planned, block=block, period=period,
                  development_dates=n, season0=season0, family_size=family_size or len(specs))
    results, live = {}, {}
    for name, spec in specs.items():
        base = _base(spec, **design)
        if n < evaluation.MIN_BLOCKS * block:
            results[name] = dict(base, status="withheld", power=None,
                                 reason=f"{n} development dates; the calculation needs {evaluation.MIN_BLOCKS} "
                                        f"complete blocks of {block}")
            continue
        if spec["kind"] == "rate":
            total = float(np.sum(spec["quota"]))
            rate = float(np.sum(spec["old"])) / total if total > 0 else float("nan")
            shifted = rate + spec["alternative"]
        else:
            rate = spec.get("baseline")
            shifted = None if rate is None else rate + spec["alternative"]
        if shifted is not None and not (0.0 <= shifted <= 1.0):
            results[name] = dict(base, status="unattainable", power=None, comparator_rate=rate,
                                 reason=f"a shift of {spec['alternative']:+.2f} from a comparator rate of {rate:.4f} "
                                        "leaves the unit interval; flagged, never clipped to an easier effect")
            continue
        live[name] = (spec, shifted)
    if not live:
        return results
    rng = np.random.default_rng(seed)
    wins = dict.fromkeys(live, 0)
    precision = {name: [] for name in live}
    for _ in range(trials):
        idx = clock_blocks(seasons, planned, block, period, rng, season0)
        inner = int(rng.integers(2 ** 32))
        tests, covered = {}, {}
        for name, (spec, shifted) in live.items():
            if spec["kind"] == "rate":
                quota, old = np.asarray(spec["quota"], dtype=float)[idx], np.asarray(spec["old"], dtype=float)[idx]
                new = rng.binomial(quota.astype(int), shifted).astype(float)

                def rate(ix, quota=quota, old=old, new=new):
                    total = quota[ix].sum(-1)
                    return np.where(total > 0, (new[ix].sum(-1) - old[ix].sum(-1)) / np.where(total > 0, total, 1),
                                    np.nan)

                tests[name] = evaluation.paired_test(np.zeros(planned), spec["boundary"], block=block, reps=reps,
                                                     seed=inner, statistic=rate)
                covered[name] = float((quota > 0).mean()) >= 0.5
            else:
                d = np.asarray(spec["differences"], dtype=float)
                centred = d - np.nanmean(d) + spec["alternative"]
                sample = centred[idx]
                tests[name] = evaluation.paired_test(sample[np.isfinite(sample)], spec["boundary"], block=block,
                                                     reps=reps, seed=inner)
                covered[name] = True
        raw = [tests[name]["raw_p"] for name in tests]
        adjusted, _ = evaluation.holm(raw + [1.0] * max(0, (family_size or 0) - len(raw)), alpha)
        for (name, test), adj in zip(tests.items(), adjusted):
            label, _ = evaluation.verdict(test, adj)
            wins[name] += label == "supported" and covered[name]
            precision[name].append(test["upper"] - test["effect"])
    for name, (spec, _) in live.items():
        value = wins[name] / trials
        base = _base(spec, **design)
        budget = float(np.median(precision[name]))
        if not estimate:
            results[name] = dict(base, status="implementation-check", power=None, subset_success=value,
                                 precision_budget_pp=budget,
                                 reason="a pilot subset verifies the implementation; it never estimates power (v04)")
            continue
        results[name] = dict(base, status="passed" if value >= TARGET else "failed", power=value,
                             precision_budget_pp=budget,
                             reason=f"simulated power {value:.3f} against the {TARGET:.0%} requirement")
    return results


def write(out, results, name="power.json"):
    """Publish the frozen assumptions and the per-comparison results (the precision budget)."""
    from Unemployment_Forecast_Benchmark.experiments import publish

    path = Path(out) / name
    publish(path, dict(assumptions=dict(trials=TRIALS, seed=SEED, target=TARGET, planned=PLANNED,
                                        alternatives=ALTERNATIVES, development="training and validation dates only"),
                       results=results))
    return path
