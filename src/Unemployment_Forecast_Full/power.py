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
undefined replicates) and, for H, every seed passes the same three coverage
gates on the sampled calendar as on the observed one. Reading choices recorded here, not decided by the protocol:
the planned calendar starts at season 0 (Q1 or January), and "enough eligible
dates" means at least `evaluation.MIN_BLOCKS` complete blocks of development
dates, the same floor the primary inference uses.
"""
from __future__ import annotations

from collections import defaultdict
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


COVERAGE = 0.05


def coverage(dates, quota, eligible):
    """v04's three coverage conditions for one encoder and seed; `quota` maps date -> matched count."""
    matched = sum(quota.get(d, 0) for d in dates)
    share = matched / eligible if eligible else 0.0
    nonempty = sum(quota.get(d, 0) > 0 for d in dates) / len(dates) if dates else 0.0
    years = defaultdict(list)
    for d in dates:
        years[d // 4].append(d)
    empty = [y for y, ds in sorted(years.items()) if len(ds) == 4 and not any(quota.get(d, 0) for d in ds)]
    reasons = []
    if share < COVERAGE:
        reasons.append(f"matched coverage {share:.2%} below 5% of {eligible} eligible partial releases")
    if nonempty < 0.5:
        reasons.append(f"nonempty quotas on {nonempty:.0%} of dates, below half")
    reasons += [f"no declaration in full annual block {y}" for y in empty]
    return dict(matched=matched, eligible=eligible, coverage=share, nonempty_dates=nonempty, empty_years=empty,
                passed=not reasons, reason="; ".join(reasons) or None)


def covered(panel, idx, season0=0):
    """Replay H coverage on the trial calendar, not the source years of its sampled dates."""
    dates = range(season0, season0 + len(idx))
    eligible = int(panel["eligible"][idx].sum())
    return all(coverage(dates, dict(zip(dates, row[idx])), eligible)["passed"] for row in panel["quotas"])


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
            results[name] = dict(base, status="unattainable", power=None, comparator_rate=rate if np.isfinite(rate) else None,
                                 reason=f"a shift of {spec['alternative']:+.2f} from a comparator rate of {rate:.4f} "
                                        "leaves the unit interval; flagged, never clipped to an easier effect")
            continue
        live[name] = (spec, shifted)
    padding = (family_size or len(specs)) - len(live)
    design["holm_padding"] = max(0, padding)
    failures = dict.fromkeys(live, 0)
    if not live:
        return results
    rng = np.random.default_rng(seed)
    wins = dict.fromkeys(live, 0)
    precision = {name: [] for name in live}
    for _ in range(trials):
        idx = clock_blocks(seasons, planned, block, period, rng, season0)
        inner = int(rng.integers(2 ** 32))
        tests, passes = {}, {}
        for name, (spec, shifted) in live.items():
            eligible = "coverage" not in spec or covered(spec["coverage"], idx, season0)
            failures[name] += int(not eligible)
            if spec["kind"] == "rate":
                quota, old = np.asarray(spec["quota"], dtype=float)[idx], np.asarray(spec["old"], dtype=float)[idx]
                new = rng.binomial(quota.astype(int), shifted).astype(float)

                def rate(ix, quota=quota, old=old, new=new):
                    total = quota[ix].sum(-1)
                    return np.where(total > 0, (new[ix].sum(-1) - old[ix].sum(-1)) / np.where(total > 0, total, 1),
                                    np.nan)

                if not quota.sum():
                    continue  # no defined rate; retain its Holm slot and count no success
                tests[name] = evaluation.paired_test(np.zeros(planned), spec["boundary"], block=block, reps=reps,
                                                     seed=inner, statistic=rate)
                passes[name] = eligible
            else:
                d = np.asarray(spec["differences"], dtype=float)
                centred = d - np.nanmean(d) + spec["alternative"]
                sample = centred[idx]
                if not np.isfinite(sample).any():
                    continue
                tests[name] = evaluation.paired_test(sample[np.isfinite(sample)], spec["boundary"], block=block,
                                                     reps=reps, seed=inner)
                passes[name] = eligible
        raw = [tests[name]["raw_p"] for name in tests]
        adjusted, _ = evaluation.holm(raw + [1.0] * max(0, (family_size or len(specs)) - len(raw)), alpha)
        for (name, test), adj in zip(tests.items(), adjusted):
            label, _ = evaluation.verdict(test, adj)
            wins[name] += label == "supported" and passes[name]
            precision[name].append(test["upper"] - test["effect"])
    for name, (spec, _) in live.items():
        value = wins[name] / trials
        base = _base(spec, coverage_failures=failures[name], **design)
        budget = float(np.median(precision[name])) if precision[name] else None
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
                                        alternatives=ALTERNATIVES,
                                        development="training and validation dates only; in-sample fitted networks",
                                        multiplicity="Holm, padding unavailable comparisons with p = 1",
                                        coverage="H: 5% per seed, half the dates and every full annual block"),
                       results=results))
    return path
