"""E9 at full scale: the literal monthly jury benchmark for Colombia, and family J (protocol v04).

The national network family of family J: violations versus free (b = 0), U MAE
versus free and versus nonlinear post (b = 0.020 pp), plus "the U margin versus
the prespecified protected SARIMA regression" (b = 0.020 pp). v04 Inference:
"Family J contains, per linked encoder and the national network, the violation
difference with b=0 and the two MAE differences with b=0.020 pp against free and
post, plus the national protected-regression comparison. Use Holm at 0.05
separately in each family." The six linked comparisons come from E8's
`family-j-inputs.json`; absent, they are untestable with that reason, never
silently dropped. Blocks are four quarters for the linked comparisons and twelve
months for the national ones.

v04 also says the historical 24-month evaluation "contains only two
nonoverlapping annual blocks and is descriptive": the six-block floor of
`evaluation.verdict` leaves the national verdicts inconclusive on it, by rule.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from Unemployment_Forecast import accounting, evaluation, monthly
from Unemployment_Forecast_Benchmark import experiments

from Unemployment_Forecast_Full import manifest, power, significance, strata

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v04.md",
    "sections": ["E9", "Inference"],
    "experiments": ["E9"],
    "invariants": ["family_j_holds_all_ten_comparisons_under_one_holm",
                   "absent_linked_inputs_are_untestable_with_a_reason"],
}

FAMILY_J_SIZE = 10
LINKED = [f"J1-{e}-{k}" for e in ("GRU", "attention") for k in ("violation-vs-free", "MAE-U-vs-free", "MAE-U-vs-post")]
NATIONAL = ["J2-network-violation-vs-free", "J2-network-MAE-U-vs-free", "J2-network-MAE-U-vs-post",
            "J2-network-MAE-U-vs-protected-regression"]
METHODS = {"prior_year": "Prior year", "regression": "Regression", "protected": "Protected regression",
           "free": "Free network", "post": "Reconciled forecast", "fixed_free": "Immutable-U forecast",
           "exact": "Training projection"}
STATISTICAL = ("prior_year", "regression", "protected")


def _per_month(matrices, y, column):
    return np.mean([np.abs(m[:, column] - y[:, column]) for m in matrices], axis=0)


def _violations(matrices):
    return np.mean([(accounting.gap(m) > accounting.TOLERANCE).astype(float) for m in matrices], axis=0)


def national(forecasts, y, months):
    """The four national family-J comparisons as per-month paired differences (12-month blocks)."""
    exact_u = _per_month(forecasts["exact"], y, 2)
    spec = lambda diff, boundary, name: dict(difference=diff, boundary=boundary, block=evaluation.BLOCK_MONTHS,
                                             dates=list(months), effect_size_name=name)
    return {
        "J2-network-violation-vs-free": spec(_violations(forecasts["exact"]) - _violations(forecasts["free"]), 0.0,
                                             "violation-share difference, training projection minus free"),
        "J2-network-MAE-U-vs-free": spec(exact_u - _per_month(forecasts["free"], y, 2), evaluation.MARGIN,
                                         "U MAE difference, training projection minus free (pp)"),
        "J2-network-MAE-U-vs-post": spec(exact_u - _per_month(forecasts["post"], y, 2), evaluation.MARGIN,
                                         "U MAE difference, training projection minus reconciled (pp)"),
        "J2-network-MAE-U-vs-protected-regression": spec(exact_u - _per_month(forecasts["protected"], y, 2),
                                                         evaluation.MARGIN,
                                                         "U MAE difference, training projection minus protected "
                                                         "regression (pp)")}


def _linked(path):
    path = Path(path)
    if not path.is_file():
        return {}, {}, f"E8 family-J inputs absent at {path.name}; run E8 first"
    data = json.loads(path.read_text())
    inputs = {c["comparison"]: dict(difference=np.asarray(c["difference"], dtype=float), boundary=c["boundary"],
                                    block=c["block"], dates=c["dates"],
                                    effect_size_name=c.get("effect_size_name")) for c in data["comparisons"]}
    return inputs, data.get("power", {}), None


def _label(rows, linked_names):
    for row in rows:
        base = row["comparison"].replace("-doubled-block", "")
        row["hypothesis"], row["experiment"] = ("J1", "E8") if base in linked_names else ("J2", "E9")
    return rows


def run(out, scale=None, raw=None, context=None, linked=None, power_trials=power.TRIALS,
        power_reps=evaluation.REPETITIONS):
    out = Path(out)
    scale = {**experiments.FULL, **(scale or {})}
    record = manifest.Run("E9", out, scale)
    z = monthly.series(raw)
    ctx = monthly.quarterly_context(context)
    seeds = scale.get("national_seeds", scale["seeds"])
    epochs = min(scale["epochs"], monthly.SETTINGS["epochs"]) if scale.get("cap") else monthly.SETTINGS["epochs"]
    models = []
    result = record_run(record, z, ctx, seeds, epochs, models)
    forecasts, y, months = result["forecasts"], result["y"], result["months"]
    scores = monthly.score(forecasts, y)
    # ---------------------------------------------------------------- family J
    linked_inputs, linked_power, absent = _linked(linked or out.parent / "e8" / "family-j-inputs.json")
    inputs = dict(linked_inputs)
    inputs.update(national(forecasts, y, months))
    dev = result["development"]
    dev_months = result["development_months"]
    dev_specs = {}
    for name, spec in national(dev, result["development_y"], dev_months).items():
        dev_specs[name] = dict(kind="mean", differences=spec["difference"], boundary=spec["boundary"],
                               alternative=power.ALTERNATIVES["violation" if "violation" in name else "mae_excess"])
        if "violation" in name:
            dev_specs[name]["baseline"] = float(_violations(dev["free"]).mean())
    designed = power.family(dev_specs, seasons=np.array(dev_months) % 12, planned=power.PLANNED["monthly"],
                            block=evaluation.BLOCK_MONTHS, period=12, trials=power_trials, reps=power_reps,
                            estimate=power_trials >= power.TRIALS, family_size=FAMILY_J_SIZE)
    checks = dict(linked_power)
    checks.update(designed)
    untestable = {n: absent for n in LINKED if n not in inputs} if absent else {}
    rows = significance.primary(inputs, reps=scale["reps"], hypothesis="J", experiment="E9", family="J",
                                power=checks, expected=LINKED + NATIONAL, untestable=untestable)
    significance.write(out, _label(rows, LINKED), "significance-family-J.json")
    significance.write(out, _label(significance.doubled(inputs, reps=scale["reps"], hypothesis="J", experiment="E9"),
                                   LINKED), "significance-doubled-block.json")
    # ---------------------------------------------------------------- descriptive rows
    mae = {m: float(np.mean([np.abs(x[:, 2] - y[:, 2]) for x in forecasts[m]])) for m in STATISTICAL}
    best = min(mae, key=mae.get)
    rule = "lowest test-month U MAE among statistical controls; post hoc, descriptive only"
    exact_u = _per_month(forecasts["exact"], y, 2)
    extra = {
        "J2-network-MAE-U-vs-best-statistical": dict(
            difference=exact_u - _per_month(forecasts[best], y, 2), boundary=evaluation.MARGIN,
            block=evaluation.BLOCK_MONTHS, effect_size_name=f"U MAE difference, training projection minus {best} ({rule})"),
        "J2-network-MAE-U-vs-immutable-U": dict(
            difference=exact_u - _per_month(forecasts["fixed_free"], y, 2), boundary=evaluation.MARGIN,
            block=evaluation.BLOCK_MONTHS, effect_size_name="U MAE difference, training projection minus immutable U"),
        "J2-network-MAE-U-vs-prior-year": dict(
            difference=exact_u - _per_month(forecasts["prior_year"], y, 2), boundary=evaluation.MARGIN,
            block=evaluation.BLOCK_MONTHS, effect_size_name="U MAE difference, training projection minus prior year"),
        "J2-network-violation-vs-post": dict(
            difference=_violations(forecasts["exact"]) - _violations(forecasts["post"]), boundary=0.0,
            block=evaluation.BLOCK_MONTHS, effect_size_name="violation-share difference (equal zeros are a tie)"),
        "J2-protected-vs-regression": dict(
            difference=_per_month(forecasts["protected"], y, 2) - _per_month(forecasts["regression"], y, 2),
            boundary=evaluation.MARGIN, block=evaluation.BLOCK_MONTHS,
            effect_size_name="U MAE difference, protected minus raw regression (equal U by construction)")}
    significance.write(out, significance.supplementary(extra, reps=scale["reps"], hypothesis="J2", experiment="E9"),
                       "significance-supplementary.json")
    power.write(out, designed)
    # ---------------------------------------------------------------- tables
    protected_u = _per_month(forecasts["protected"], y, 2)
    by_method = {s["method"]: s for s in scores}
    table = []
    for key, label in METHODS.items():
        s = by_method[key]
        upper = None
        if key != "protected":
            upper = evaluation.paired_test(_per_month(forecasts[key], y, 2) - protected_u, evaluation.MARGIN,
                                           block=evaluation.BLOCK_MONTHS, reps=scale["reps"],
                                           seed=evaluation.SEED)["upper"]
        table.append(dict(method=label, source=key, months=s["months"], U_MAE=s["mae_u"], P_MAE=s["mae_p"],
                          E_MAE=s["mae_e"], mean_gap=s["mean_gap"], violations=s["violation_share"],
                          upper_vs_protected_regression=upper))
    breakdown = dict(monthly=defaultdict(dict), annual=defaultdict(dict))
    for key, label in METHODS.items():
        err = _per_month(forecasts[key], y, 2)
        for m, e in zip(months, err):
            breakdown["monthly"][monthly.month_label(m)][label] = float(e)
        years = defaultdict(list)
        for m, e in zip(months, err):
            years[m // 12].append(e)
        for year, values in years.items():
            breakdown["annual"][str(year)][label] = float(np.mean(values))
    verdicts = {r["comparison"]: r["verdict"] for r in rows}
    summary = dict(experiment="E9", scale=scale["label"], family="J", family_size=FAMILY_J_SIZE, lane="D",
                   months=len(months), seeds=list(seeds), verdicts=verdicts, best_statistical=METHODS[best],
                   best_statistical_rule=rule,
                   mae_u={METHODS[s["method"]]: s["mae_u"] for s in scores if s["method"] in METHODS},
                   linked_inputs="absent" if absent else "read", power={n: r["status"] for n, r in designed.items()},
                   note="the 24-month historical evaluation has two annual blocks and is descriptive (v04)",
                   reps=scale["reps"], seed=evaluation.SEED)
    experiments.publish(out / "tables/methods.json", table)
    experiments.publish(out / "tables/scores.json", scores)
    experiments.publish(out / "tables/breakdown.json", {k: dict(v) for k, v in breakdown.items()})
    experiments.publish(out / "illustrative/origins.json", illustrate(z, result, seeds))
    logs = [dict(model=f"{r['arm']}-national", **r) for r in result["logs"]]
    significance.history(out, "e9", logs)
    experiments.publish(out / "tables/loss-trajectory.json", significance.loss_trajectory(
        logs, ("loss_P", "loss_E", "loss_U", "loss")))
    for arm, matrices in forecasts.items():
        for n, matrix in enumerate(matrices):
            record.predictions(f"{arm}-{n}", [monthly.month_label(m) for m in months], matrix, target=y,
                               source=f"{arm}-seed{seeds[n]}" if arm in ("free", "exact", "post", "fixed_free")
                               else arm)
    strata.record(out, strata.national(z))
    record.splits({"train": result["train"]["keys"], "val": result["val"]["keys"], "test": list(months)})
    record.controls(["prior year (same month)", "regression with SARIMA errors (raw)",
                     "protected regression (fixed-U projection of the raw regression)",
                     "nonlinear post-projection", "immutable-U projection"])
    record.abstention("not applicable: the national arm issues no structural claim")
    record.write()
    experiments.publish(out / "summary.json", summary)
    return summary


def record_run(record, z, ctx, seeds, epochs, models):
    """monthly.run with development forecasts, each fit stored in the manifest with its checkpoint."""
    def run_fit(arm, seed, call):
        name = f"national-{arm}-{seed}"
        result = record.fit(name, call, encoder="additive", arm=f"national-{arm}", seed=seed,
                            model=lambda r: r["model"], log=lambda r: r["log"],
                            selected=lambda r: next(x["epoch"] for x in r["log"] if x["selected"]))
        if result is None:
            # A missing seed breaks the matched comparison. Never score a partial panel.
            raise RuntimeError(f"{name} failed: {record.record['runs'][-1]['error']}")
        return result

    try:
        return monthly.run(z, ctx, seeds=seeds, epochs=epochs, development=True, models=models, channels=True,
                           run_fit=run_fit)
    finally:
        # Keep the fit evidence even if training or subsequent scoring fails.
        record.write()


def illustrate(z, result, seeds=None):
    """Select both examples from evaluated months, relative to the latest observed break."""
    months = list(result["months"])
    eligible = sorted(m for m in months if monthly.eligible(z, m))
    first = eligible[0] if eligible else None
    end = max(months, default=None)
    breaks = sorted(m for m, (_, flag) in z.items() if flag and end is not None and m <= end)
    after = next((m for m in eligible if m > breaks[-1]), None) if breaks else None

    def origin(m):
        if m is None:
            return None
        row = dict(month=monthly.month_label(m), reference=z[m][0].tolist(),
                   history=[dict(month=monthly.month_label(k), rates=z[k][0].tolist())
                            for k in range(m - 8, m) if k in z])
        i = months.index(m)
        row["forecasts"] = {METHODS[k]: [float(v) for v in np.mean([x[i] for x in result["forecasts"][k]], 0)]
                            for k in METHODS}
        if seeds is not None:
            row["seed_forecasts"] = {
                label: [dict(seed=int(seed), triplet=matrix[i].tolist())
                        for seed, matrix in zip(seeds, result["forecasts"][k], strict=True)]
                for k, label in METHODS.items() if k not in STATISTICAL
            }
        return row

    example = origin(first)
    return dict(first_origin=example, first_post_break_origin=example if after == first else origin(after),
                breaks=[monthly.month_label(b) for b in breaks])
