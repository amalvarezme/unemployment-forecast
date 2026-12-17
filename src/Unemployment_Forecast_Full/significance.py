"""Significance records in Smith's schema, with every verdict rule protocol v04 declares.

The test is the one the protocol fixes and `Unemployment_Forecast.evaluation`
implements (paired centred circular block bootstrap, one-sided upper bound, Holm
within a declared family); this module only runs it over a family of declared
comparisons and writes what it returned, never a second implementation of it.

v04 "Inference": "More than 5% undefined replicates, fewer than six complete
primary blocks, failed design-power check or unexplained missing comparisons
make the affected verdict inconclusive." The first two are
`evaluation.verdict`'s own rules; this module adds the other two, and keeps the
statistical reading beside the gated verdict so that nothing is hidden. "Treat
remaining controls and doubled block lengths as descriptive; if testing
supplementary comparisons report Benjamini-Hochberg-adjusted p-values
separately" -- `supplementary` and `doubled` write those rows apart from the
primary family. "Save the reason for an untestable claim; an empty row is not
evidence" -- `untestable` comparisons are written with their reason and no number.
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
    "invariants": ["rows_follow_the_smith_schema", "failed_design_power_check_makes_the_verdict_inconclusive",
                   "unexplained_missing_comparisons_make_the_family_inconclusive"],
}

TEST = "paired centred circular moving-block bootstrap"
EFFECT = "mean paired difference over target dates (pp)"


def _run(spec, *, reps, seed, factor=1):
    block = spec["block"] * factor
    if "statistic" in spec:
        return evaluation.paired_test(np.zeros(spec["n"]), spec["boundary"], block=block, reps=reps,
                                      seed=seed, statistic=spec["statistic"])
    return evaluation.paired_test(spec["difference"], spec["boundary"], block=block, reps=reps, seed=seed)


def _row(name, test, spec, *, p_adjusted, correction, verdict, reason, hypothesis, experiment, family):
    return dict(comparison=name, test=f"{TEST} (block {test['block']})", statistic=test["effect"],
                p_value=test["raw_p"], p_adjusted=float(p_adjusted), correction=correction,
                effect_size=test["effect"], effect_size_name=spec.get("effect_size_name", EFFECT),
                ci_low=test["lower_basic"], ci_high=test["upper_basic"], n=test["n"], alpha=test["alpha"],
                hypothesis=hypothesis, experiment=experiment, family=family, boundary=test["boundary"],
                upper_one_sided=test["upper"], blocks=test["blocks"], block=test["block"], reps=test["reps"],
                seed=test["seed"], undefined_share=test["undefined_share"], verdict=verdict, reason=reason)


def primary(inputs, *, reps, hypothesis, experiment, family, power=None, expected=None, untestable=None,
            gates=None, seed=evaluation.SEED, alpha=evaluation.ALPHA):
    """One declared family: Holm over `inputs`, then every v04 gate on each verdict.

    `inputs` maps a stable comparison name to `difference` (per ordered date) or
    `statistic` with `n` (rates recomputed from date sums), plus `boundary` and
    `block`. `power` maps a name to its design-power result; a check that did
    not run, or did not pass, leaves the verdict inconclusive. `expected` lists
    the family's declared comparisons; one absent from both `inputs` and
    `untestable` (name -> saved reason) makes every verdict of the family
    inconclusive. `gates` maps a name to `(ok, reason)` for experiment-specific
    conditions such as coverage.
    """
    tests = {name: _run(spec, reps=reps, seed=seed) for name, spec in inputs.items()}
    held = evaluation.family(tests, alpha) if tests else []
    untestable = dict(untestable or {})
    missing = [n for n in (expected or []) if n not in inputs and n not in untestable]
    rows = []
    for result in held:
        name = result["comparison"]
        reasons = []
        if missing:
            reasons.append("unexplained missing comparison(s): " + ", ".join(missing))
        check = (power or {}).get(name)
        if check is None:
            reasons.append("design-power check not run")
        elif check.get("status") != "passed":
            reasons.append(f"failed design-power check ({check.get('status')}, power {check.get('power')})")
        ok, why = (gates or {}).get(name, (True, None))
        if not ok:
            reasons.append(why)
        verdict, reason = result["verdict"], result["reason"]
        if reasons:
            reason = "; ".join(reasons) + f" (statistical reading: {verdict}, {reason})"
            verdict = "inconclusive"
        row = _row(name, tests[name], inputs[name], p_adjusted=result["adjusted_p"], correction="Holm",
                   verdict=verdict, reason=reason, hypothesis=hypothesis, experiment=experiment, family=family)
        row.update(statistical_verdict=result["verdict"], rejected=result["rejected"])
        rows.append(row)
    for name, why in untestable.items():
        rows.append(dict(comparison=name, test=TEST, statistic=None, p_value=None, p_adjusted=None,
                         correction="Holm", effect_size=None, effect_size_name=EFFECT, ci_low=None, ci_high=None,
                         n=0, alpha=alpha, hypothesis=hypothesis, experiment=experiment, family=family,
                         verdict="untestable", reason=why))
    return rows


def supplementary(inputs, *, reps, hypothesis, experiment, factor=1, suffix="", seed=evaluation.SEED,
                  reason="supplementary comparison; descriptive (v04 Inference)"):
    """Descriptive rows with Benjamini-Hochberg-adjusted p-values, reported apart from the family."""
    # A block at or beyond the calendar length resamples the whole calendar every time: the interval
    # collapses and the p-value is an artefact, so that row is undefined with its reason, never a number.
    spans = {name: (spec["block"] * factor, _length(spec)) for name, spec in inputs.items()}
    tests = {name: _run(spec, reps=reps, seed=seed, factor=factor) for name, spec in inputs.items()
             if spans[name][0] < spans[name][1]}
    names = list(tests)
    adjusted = dict(zip(names, evaluation.benjamini_hochberg([tests[n]["raw_p"] for n in names]))) if names else {}
    rows = []
    for name, spec in inputs.items():
        if name in tests:
            rows.append(_row(name + suffix, tests[name], spec, p_adjusted=adjusted[name],
                             correction="Benjamini-Hochberg", verdict="descriptive", reason=reason,
                             hypothesis=hypothesis, experiment=experiment, family="descriptive"))
            continue
        block, n = spans[name]
        rows.append(dict(comparison=name + suffix, test=f"{TEST} (block {block})", statistic=None, p_value=None,
                         p_adjusted=None, correction="Benjamini-Hochberg", effect_size=None,
                         effect_size_name=spec.get("effect_size_name", EFFECT), ci_low=None, ci_high=None, n=n,
                         alpha=evaluation.ALPHA, hypothesis=hypothesis, experiment=experiment, family="descriptive",
                         boundary=spec["boundary"], block=block, verdict="undefined",
                         reason=f"block length {block} is not shorter than the {n} target dates: every resample "
                                "is the whole calendar, so the interval and p-value are undefined"))
    return rows


def _length(spec):
    return int(spec["n"]) if "statistic" in spec else len(spec["difference"])


def doubled(inputs, *, reps, hypothesis, experiment, seed=evaluation.SEED):
    """v04 sensitivity: the same comparisons with doubled block length, descriptive only."""
    return supplementary(inputs, reps=reps, hypothesis=hypothesis, experiment=experiment, factor=2,
                         suffix="-doubled-block", seed=seed,
                         reason="doubled block length; descriptive sensitivity (v04 Inference)")


def write(out, rows, name="significance.json"):
    from Unemployment_Forecast_Benchmark.experiments import publish

    path = Path(out) / name
    publish(path, rows)
    return path


def history(out, name, logs):
    """Per-epoch records as `history-<name>.json`: one row per epoch with seed and model columns."""
    from Unemployment_Forecast_Benchmark.experiments import publish

    path = Path(out) / f"history-{name}.json"
    publish(path, [dict(row) for row in logs])
    return path


def loss_trajectory(logs, components, validation="val_loss"):
    """v04 loss table: per arm, epoch and component, training and validation mean and SD over seeds."""
    groups = defaultdict(list)
    selected = defaultdict(list)
    for row in logs:
        groups[row["model"], row["epoch"]].append(row)
        if row.get("selected"):
            selected[row["model"]].append(row["epoch"])
    table = []
    for (model, epoch), rows in sorted(groups.items()):
        for component in components:
            # Only the triplet MSE corresponds to the aggregate validation loss. The
            # structural trial's val_loss is a U MAE checkpoint score, not its objective.
            key = f"val_{component}"
            if component == "loss_data" and not any(key in r for r in rows):
                key = validation
            elif component == "loss" and "loss_point" in rows[0]:
                key = None
            val = np.array([r[key] for r in rows if key and r.get(key) is not None], dtype=float)
            values = np.array([r[component] for r in rows if component in r], dtype=float)
            if not len(values):
                continue
            table.append(dict(arm=model, epoch=epoch, component=component, training_mean=float(values.mean()),
                              training_sd=float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                              validation_mean=float(val.mean()) if len(val) else None,
                              validation_sd=float(val.std(ddof=1)) if len(val) > 1 else None,
                              selected_checkpoint=sorted(selected[model])))
    return table
