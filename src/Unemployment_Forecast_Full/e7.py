"""E7 at full scale: reporting coverage and forecast non-inferiority, family H (protocol v04).

Adds to the pilot computation what v04 declares for E7:

* the v3 comparator re-estimated on the proposed model's windows and calibrated
  box, with the fixed-band configuration and the archived mixture as
  sensitivities (`linked.V3_CONFIGS`);
* the v3 outcome is its actual re-encoding on the complete table ("Compare
  actual re-encoding with v3 rather than only the old fixed-mask metric"); the
  frozen masked effect, used by the pilot, is a descriptive sensitivity;
* the coverage gates (5% matched coverage per encoder and seed, nonempty quotas
  on half the dates, a declaration in every full annual block), unmatched and
  shared cases, the zero-correction share, out-of-box failures, the B2,
  later-date and natural strata, parameter counts, training-only OLS on all targets
  and origin-refitted OLS as a descriptive robustness check only;
* design power on development dates and the doubled-block sensitivity;
* the five fitted v4 ablations and the deterministic zero correction. These
  descriptive rows never enter H. Direction is the certified cycle sign on
  issued rows, not the latent response sign or a subsequent U movement;
* per-epoch histories, predictions and the illustrative pair per encoder.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch as t

from Unemployment_Forecast import baselines, evaluation, joint, releases, retraction
from Unemployment_Forecast.joint import TOL
from Unemployment_Forecast_Benchmark import experiments

from Unemployment_Forecast_Full import linked, manifest, power, significance, strata

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v04.md",
    "sections": ["E7"],
    "experiments": ["E7"],
    "invariants": ["coverage_gates_are_measured_per_encoder_and_seed"],
}

COVERAGE = power.COVERAGE
STRATA = ("primary", "b2", "later", "natural")
SENSITIVITIES = ("fixed-band", "archived-mixture")
LABELS = {"primary": "Predecessor", "fixed-band": "Predecessor (fixed band)",
          "archived-mixture": "Predecessor (archived mixture)"}
ABLATIONS = {"pooled": "Pooled effects", "static": "Static regime", "erm": "No robust term",
             "rational": "Free rational response", "linear": "Linear slope"}
NO_FLOW = "No structural flow"


def tag(encoder):
    return encoder.upper() if encoder == "gru" else encoder


coverage = power.coverage


def _issue_rows(keys, correction, effect, m):
    return [(k[0], i % m, float(correction[i]), None if not np.isfinite(effect[i]) else float(effect[i]))
            for i, k in enumerate(keys)]


def _by_date(keys, rows):
    out = defaultdict(list)
    for key, row in zip(keys, rows):
        out[key[1]].append(row)
    return out


def score_v4(net, d):
    with t.no_grad():
        lo, hi = net(d)
        delta = joint.decision(d, lo, hi)
        effect = net(d, d["truth"])
        pred = joint.forecast(d, delta)
    return dict(lo=lo.numpy(), hi=hi.numpy(), correction=delta.numpy(), effect=effect.numpy(), pred=pred.numpy(),
                out_of_box=((delta.abs() > TOL) & ~d["inside"] & d["known"]).numpy())


def score_v3(net, masked, full, m):
    sh = baselines.shifts(net, masked)
    correction = np.where(sh["active"], sh["effect"], 0.)
    if full is not None:
        fs = baselines.shifts(net, full)
        effect = np.where(fs["active"], fs["effect"], 0.)[np.arange(len(correction)) // m]
    else:
        effect = np.full(len(correction), np.nan)   # an unobserved full table cannot be declared
    return dict(correction=correction, effect=effect, frozen=sh.get("frozen_shift", np.full(len(correction), np.nan)),
                pred=sh["forecast"], out_of_box=None)


def _parameters(net):
    return int(sum(p.numel() for p in net.parameters()))


def _effective_parameters(net, train):
    """Count active neural coordinates, not a claim of equal functional capacity.

    Exclude unused position slots, untrained or disabled country rows and
    bypassed output channels. The common regression is counted separately.
    """
    linked_head = isinstance(net, joint.Head)
    steps = 3 if linked_head else 4
    active = _parameters(net) - net.position[:, :-steps].numel()
    if linked_head:
        countries = set(train["country"].tolist()) - {0} if net.arm != "pooled" else set()
        active -= (net.deviation.num_embeddings - len(countries)) * net.deviation.embedding_dim
        outputs = {"linear": 1, "rational": 4}.get(net.arm, net.head.out_features)
        active -= (net.head.out_features - outputs) * (net.head.in_features + 1)
    return active


def direction_counts(d, correction, rows):
    """Count signed cycle declarations against completed q−1 tables, including out-of-box outcomes."""
    issued = np.abs(correction[rows]) > TOL
    truth = d["truth"].numpy()[rows]
    known = d["known"].numpy()[rows] & np.isfinite(truth)
    right = ((d["lo"].numpy()[rows] > TOL) & (truth > TOL)) | ((d["hi"].numpy()[rows] < -TOL) & (truth < -TOL))
    return dict(direction_correct=int((issued & known & right).sum()), direction_scored=int((issued & known).sum()),
                direction_unknown=int((issued & ~known).sum()))


def _controls(d, fits):
    # Eq. 6 with c=0 is exactly the common coherent OLS anchor, not a neural fit.
    zero = np.zeros(len(d["keys"]))
    controls = {NO_FLOW: dict(pred=d["base"].numpy(), correction=zero, effect=zero, out_of_box=zero)}
    for arm, fit in fits.items():
        if fit is not None:
            controls[ABLATIONS[arm]] = score_v4(fit[0], d)
    return controls


def _matched_groups(d, new, old, rows, m):
    """Re-rank on the selected roster, keeping original mask indices for the tie rule."""
    keys = [d["keys"][i] for i in rows]

    def grouped(score):
        issued = _issue_rows(d["keys"], score["correction"], score["effect"], m)
        return _by_date(keys, [issued[i] for i in rows])

    a, b = grouped(new), grouped(old)
    return [retraction.compare(b[q], a[q]) for q in sorted(a)]


def _matched_counts(events, cmp, side):
    events["matched"] += cmp["quota"]
    events["reversals"] += cmp[side + "_flip"]
    events["erasures"] += cmp[side + "_erased"]
    events["unknown"] += cmp[side + "_unknown"]
    events["unmatched"] += cmp[side + "_issued"] - cmp["quota"]
    if side == "new":
        events["shared"] += len(set(cmp["new_selection"]) & set(cmp["old_selection"]))


def rolling_ols(clean, masked):
    """Descriptive one-quarter forecasts with only the observable q-1 carry, never its completion."""
    previous, visible = masked["previous"], masked["visible"]
    shown = t.where(visible.isnan(), previous, visible)
    carry = t.where(masked["active"][:, None, None], shown, previous)
    rates = releases.linked_rates(carry).numpy()
    forecasts = np.full_like(rates, np.nan)
    prefixes = {}
    for i, key in enumerate(masked["keys"]):
        country, q = key
        if key not in prefixes:
            history = {(c, k): v for (c, k), v in clean.items() if c == country and k < q - 1}
            prefixes[key] = experiments._linked_series(history, country)
        prefix = prefixes[key]
        if not all(lag in prefix for lag in range(q - strata.MIN_SEGMENT, q - 1)):
            continue
        series = {**prefix, q - 1: (rates[i], False)}
        forecasts[i] = baselines.lagged_ols(series, q, 4, min_length=strata.MIN_SEGMENT)
    return forecasts


def _mae_rows(d, pred, seed, rows):
    errors = np.abs(pred[:, 2] - d["y"].numpy()[:, 2])
    return [(d["keys"][i][1], d["keys"][i][0], seed, i, float(errors[i])) for i in rows]


def _roster(rows):
    return dict(dates=sorted({r[0] for r in rows}), origins=len({r[:2] for r in rows}), decisions=len(rows))


def _rate_spec(acc, block):
    dates = sorted(acc["quota"])
    a, b, c = (np.array([acc[k][d] for d in dates], dtype=float) for k in ("new", "old", "quota"))

    def rate(ix, a=a, b=b, c=c):
        total = c[ix].sum(-1)
        return np.where(total > 0, (a[ix].sum(-1) - b[ix].sum(-1)) / np.where(total > 0, total, 1), np.nan)

    return dict(statistic=rate, n=len(dates), boundary=0.0, block=block, dates=dates, quota=c, old=b,
                effect_size_name="matched retraction-rate difference, v4 minus v3 (pooled over seeds)")


def _mae_spec(new, old, boundary=evaluation.MARGIN):
    if not new:
        return None
    dates, a = evaluation.aggregate(*zip(*new))
    _, b = evaluation.aggregate(*zip(*old))
    return dict(difference=a - b, boundary=boundary, block=evaluation.BLOCK_QUARTERS, dates=dates,
                effect_size_name="U MAE difference, v4 minus fixed training-only OLS (pp)")


def run(out, scale=None, source=None, power_trials=power.TRIALS, power_reps=evaluation.REPETITIONS):
    out = Path(out)
    scale = {**experiments.FULL, **(scale or {})}
    record = manifest.Run("E7", out, scale)
    ctx = linked.setup(source, scale)
    record.inputs(releases=ctx["source"])
    m = len(ctx["masks"])
    train, val = linked.v4(ctx, "train"), linked.v4(ctx, "val")
    keys = dict(ctx["keys"])
    batches = {s: linked.v4(ctx, s) for s in ("primary", "later", "natural", "dev")}
    v3 = {c: linked.v3(ctx, c, ("val", "primary", "later", "natural", "dev")) for c in linked.V3_CONFIGS}
    full = linked.v4(ctx, "primary", "full")
    full_rolling = rolling_ols(ctx["clean"], v3["primary"]["primary_full"]) if full else None
    rolling, ids = {}, {}
    for stratum, d in batches.items():
        if d is None:
            continue
        if not t.isfinite(d["base"]).all():
            raise ValueError(f"Nonfinite training-only OLS forecast in {stratum}")
        ids[stratum] = [(*key, i % m if stratum != "natural" else 0) for i, key in enumerate(d["keys"])]
        record.predictions(f"fixed-ols-{stratum}", ids[stratum], d["base"].numpy(), target=d["y"].numpy(),
                           source="fixed training-only OLS", fmt="npz")
        if stratum != "dev":
            record.predictions(f"v4-no-flow-{stratum}", ids[stratum], d["base"].numpy(), target=d["y"].numpy(),
                               source=f"fixed-ols-{stratum} (zero correction)", fmt="npz")
            rolling[stratum] = rolling_ols(ctx["clean"], v3["primary"][stratum])
            present = np.flatnonzero(np.isfinite(rolling[stratum][:, 2]))
            record.predictions(f"rolling-ols-{stratum}", [ids[stratum][i] for i in present], rolling[stratum][present],
                               target=d["y"].numpy()[present], source="rolling OLS (descriptive)", fmt="npz")
    fixed_roster = {(c, q) for c, q, _ in ids.get("primary", [])}
    b2 = set(keys["b2"])
    replay = {name: (d, old) for name, d, old in linked.sensitivity_batches(ctx)}
    toy, toy_masked, toy_full = linked.witness(ctx)
    sensitivities = []
    # acc[encoder][stratum][comparator] -> date sums; plus per-seed quotas for coverage
    acc = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: dict(new=defaultdict(float),
                                                                           old=defaultdict(float),
                                                                           quota=defaultdict(float)))))
    events = defaultdict(lambda: defaultdict(float))
    seed_quota = defaultdict(lambda: defaultdict(float))
    dev_quota = defaultdict(lambda: defaultdict(float))
    dev_eligible = defaultdict(int)
    dev_batch = batches["dev"]
    if dev_batch is not None:
        for (_, date), valid in zip(dev_batch["keys"], dev_batch["valid"].tolist()):
            dev_eligible[date] += int(valid)
    mae = defaultdict(list)
    params, effective, logs, illustrative, gates = {}, {}, [], [], {}
    fit_errors = {}
    for encoder in experiments.ENCODERS:
        examples = []
        params[encoder, NO_FLOW] = effective[encoder, NO_FLOW] = 0
        for seed in scale["seeds"]:
            fitted = linked.fit_v4(record, train, val, encoder, seed, scale["epochs"])
            olds = {c: linked.fit_v3(record, v3[c], encoder, seed, scale["epochs"], c) for c in linked.V3_CONFIGS}
            ablated = {arm: linked.fit_v4(record, train, val, encoder, seed, scale["epochs"], arm)
                       for arm in ABLATIONS}
            fits = {"Proposed": fitted, **{LABELS[c]: fit for c, fit in olds.items()},
                    **{ABLATIONS[arm]: fit for arm, fit in ablated.items()}}
            for method, result in fits.items():
                if result is not None:
                    logs += result[2]
                    params[encoder, method] = _parameters(result[0])
                    effective[encoder, method] = _effective_parameters(result[0], train)
            if fitted is None or olds["primary"] is None:
                continue
            for stratum in ("primary", "later", "natural", "dev"):
                d = batches[stratum]
                if d is None:
                    continue
                new = score_v4(fitted[0], d)
                record.predictions(f"v4-{encoder}-{seed}-{stratum}", ids[stratum],
                                   new["pred"], target=d["y"].numpy(), source=f"v4-joint-{encoder}-{seed}", fmt="npz")
                controls = _controls(d, ablated) if stratum != "dev" else {}
                for arm, method in ABLATIONS.items():
                    if method in controls:
                        name = f"v4-{arm}-{encoder}-{seed}"
                        record.predictions(f"{name}-{stratum}", ids[stratum], controls[method]["pred"],
                                           target=d["y"].numpy(), source=name, fmt="npz")
                comparators = {}
                new_rows = _issue_rows(d["keys"], new["correction"], new["effect"], m if stratum != "natural" else 1)
                for c, r in olds.items():
                    if r is None or stratum not in v3[c]:
                        continue
                    old = score_v3(r[0], v3[c][stratum], v3[c].get(stratum + "_full"), m if stratum != "natural" else 1)
                    comparators[LABELS[c]] = old
                    name = f"v3-{c}-{encoder}-{seed}"
                    record.predictions(f"{name}-{stratum}", ids[stratum], old["pred"], target=d["y"].numpy(),
                                       source=name, fmt="npz")
                    variants = {c: old["effect"]}
                    if c == "primary":
                        variants["frozen"] = old["frozen"]
                    for label, effect in variants.items():
                        old_rows = _issue_rows(v3[c][stratum]["keys"], old["correction"], effect,
                                               m if stratum != "natural" else 1)
                        new_by, old_by = _by_date(d["keys"], new_rows), _by_date(v3[c][stratum]["keys"], old_rows)
                        for date in sorted(new_by):
                            subsets = [stratum] + (["b2"] if stratum == "primary" and any(
                                k[1] == date and k in b2 for k in keys["primary"]) else [])
                            cmp = retraction.compare(old_by.get(date, []), new_by[date])
                            for sub in subsets:
                                a = acc[encoder][sub][label]
                                a["new"][date] += cmp["new_retracted_high"]
                                a["old"][date] += cmp["old_retracted_low"]
                                a["quota"][date] += cmp["quota"]
                                if label == "primary":
                                    for side, name in (("new", "Proposed"), ("old", "Predecessor")):
                                        _matched_counts(events[encoder, sub, name], cmp, side)
                                    if sub == "dev":
                                        dev_quota[encoder, seed][date] = cmp["quota"]
                                    if sub == "primary":
                                        seed_quota[encoder, seed][date] += cmp["quota"]
                subsets = {stratum: range(len(d["keys"]))}
                if stratum == "primary":
                    subsets["b2"] = [i for i, k in enumerate(d["keys"]) if k in b2]
                for sub, rows in subsets.items():
                    predecessor = comparators["Predecessor"]
                    p = events[encoder, sub, "Predecessor"]
                    p["rows"] += len(rows)
                    p["zero"] += int((np.abs(predecessor["correction"][rows]) <= TOL).sum())
                    for method, result in {"Proposed": new, **controls}.items():
                        e = events[encoder, sub, method]
                        e["rows"] += len(rows)
                        e["eligible"] += int(d["valid"].numpy()[rows].sum())
                        e["zero"] += int((np.abs(result["correction"][rows]) <= TOL).sum())
                        e["out_of_box"] += int(result["out_of_box"][rows].sum())
                        for key, count in direction_counts(d, result["correction"], rows).items():
                            e[key] += count
                        if method != "Proposed":
                            masks = m if stratum != "natural" else 1
                            for cmp in _matched_groups(d, result, predecessor, rows, masks):
                                _matched_counts(e, cmp, "new")
                        mae[encoder, sub, method] += _mae_rows(d, result["pred"], seed, rows)
                    mae[encoder, sub, "Observable regression"] += _mae_rows(d, d["base"].numpy(), seed, rows)
                    mae[encoder, sub, "Predecessor"] += _mae_rows(d, predecessor["pred"], seed, rows)
                    if stratum in rolling:
                        peer = rolling[stratum]
                        paired = [i for i in rows if np.isfinite(peer[i, 2])]
                        mae[encoder, sub, "Proposed on rolling roster"] += _mae_rows(d, new["pred"], seed, paired)
                        mae[encoder, sub, "Rolling OLS"] += _mae_rows(d, peer, seed, paired)
                if stratum == "primary":
                    toy_old = score_v3(olds["primary"][0], toy_masked, toy_full, 1)
                    toy_new = score_v4(fitted[0], toy)
                    witness = linked.witness_record(toy, {"Proposed": toy_new["pred"],
                                                          "Predecessor": toy_old["pred"],
                                                          "Observable OLS": toy["base"].numpy(),
                                                          **{method: result["pred"] for method, result in
                                                             _controls(toy, ablated).items()}})
                    complete = {"Proposed": score_v4(fitted[0], full)["pred"], "Observable OLS": full["base"].numpy(),
                                **{name: result["pred"] for name, result in _controls(full, ablated).items()}}
                    for config, fit in olds.items():
                        if fit is not None:
                            complete[LABELS[config]] = baselines.shifts(fit[0], v3[config]["primary_full"])["forecast"]
                    examples.append((seed, new, {**comparators, **controls}, witness, complete))
                    subset = linked.distinct_rows(ctx["masks"], d["keys"])
                    sensitivities += _sensitivity(encoder, seed, "distinct-template", d, new,
                                                  comparators["Predecessor"], m, subset)
                    for label, (batch, masked) in replay.items():
                        previous = score_v3(olds["primary"][0], masked, v3["primary"]["primary_full"], m)
                        sensitivities += _sensitivity(encoder, seed, label, batch, score_v4(fitted[0], batch),
                                                      previous, m, range(len(batch["keys"])))
        if examples:
            illustrative.extend(_illustrate(encoder, batches["primary"], m, examples, rolling["primary"],
                                             full_rolling, ctx["clean"]))
        primary_eligible = int(batches["primary"]["valid"].sum()) if batches["primary"] else 0
        checks = [coverage(sorted(acc[encoder]["primary"]["primary"]["quota"]), seed_quota[encoder, s],
                           int(primary_eligible)) for s in scale["seeds"]]
        failed = [f"seed {s}: {c['reason']}" for s, c in zip(scale["seeds"], checks) if not c["passed"]]
        failures = [f"{r['name']}: {r['error']}" for r in record.record["runs"]
                    if r["status"] == "failed" and r["encoder"] == encoder and r["arm"] in ("v4-joint", "v3-primary")]
        fit_errors[encoder] = "; ".join(failures)
        reasons = failures + (["coverage conditions not met: " + "; ".join(failed)] if failed else [])
        gates[encoder] = (not reasons, "; ".join(reasons) or None)
        events[encoder, "primary", "coverage_checks"] = {str(s): c for s, c in zip(scale["seeds"], checks)}
    # ---------------------------------------------------------------- family H, sensitivities, power
    inputs, supplementary, dev_specs, untestable = {}, {}, {}, {}
    for encoder in experiments.ENCODERS:
        name = tag(encoder)
        quota = acc[encoder]["primary"]["primary"]["quota"]
        if sum(quota.values()):
            inputs[f"H6-risk-{name}"] = _rate_spec(acc[encoder]["primary"]["primary"], evaluation.BLOCK_QUARTERS)
        elif quota:
            untestable[f"H6-risk-{name}"] = "zero matched declarations across all primary dates"
        if not quota and (not keys["primary"] or fit_errors[encoder]):
            for kind in ("risk", "MAE"):
                untestable[f"H6-{kind}-{name}"] = fit_errors[encoder] or "no primary windows"
        spec = _mae_spec(mae[encoder, "primary", "Proposed"], mae[encoder, "primary", "Observable regression"])
        if spec:
            inputs[f"H6-MAE-{name}"] = spec
        for label, suffix in (("fixed-band", "vs-v3-fixed-band"), ("archived-mixture", "vs-v3-archived-mixture"),
                              ("frozen", "frozen-v3-effect")):
            if sum(acc[encoder]["primary"][label]["quota"].values()):
                supplementary[f"H6-risk-{name}-{suffix}"] = _rate_spec(acc[encoder]["primary"][label],
                                                                       evaluation.BLOCK_QUARTERS)
        for sub in ("b2", "later"):
            if sum(acc[encoder][sub]["primary"]["quota"].values()):
                supplementary[f"H6-risk-{name}-{sub}"] = _rate_spec(acc[encoder][sub]["primary"],
                                                                    evaluation.BLOCK_QUARTERS)
            spec = _mae_spec(mae[encoder, sub, "Proposed"], mae[encoder, sub, "Observable regression"])
            if spec:
                supplementary[f"H6-MAE-{name}-{sub}"] = spec
        spec = _mae_spec(mae[encoder, "primary", "Proposed on rolling roster"], mae[encoder, "primary", "Rolling OLS"])
        if spec:
            supplementary[f"H6-MAE-{name}-vs-rolling-OLS"] = dict(
                spec, effect_size_name="U MAE difference, v4 minus origin-refitted rolling OLS (pp; descriptive)")
        dev = acc[encoder]["dev"]["primary"]
        if dev["quota"]:
            r = _rate_spec(dev, evaluation.BLOCK_QUARTERS)
            dev_specs[f"H6-risk-{name}"] = dict(kind="rate", quota=r["quota"], old=r["old"], dates=r["dates"],
                                                alternative=power.ALTERNATIVES["retraction_risk"], boundary=0.0)
        spec = _mae_spec(mae[encoder, "dev", "Proposed"], mae[encoder, "dev", "Observable regression"])
        if spec:
            dev_specs[f"H6-MAE-{name}"] = dict(kind="mean", differences=spec["difference"], dates=spec["dates"],
                                               alternative=power.ALTERNATIVES["mae_excess"], boundary=evaluation.MARGIN)
    expected = [f"H6-{kind}-{tag(e)}" for kind in ("risk", "MAE") for e in experiments.ENCODERS]
    calendar_dates = sorted({d for s in dev_specs.values() for d in s["dates"]})
    aligned = {}
    for name, spec in dev_specs.items():   # the joint development panel: one row per development date
        position = {d: i for i, d in enumerate(spec["dates"])}
        pick = [position.get(d) for d in calendar_dates]
        if spec["kind"] == "rate":
            aligned[name] = dict(spec, quota=np.array([spec["quota"][i] if i is not None else 0. for i in pick]),
                                 old=np.array([spec["old"][i] if i is not None else 0. for i in pick]))
        else:
            aligned[name] = dict(spec, differences=np.array([spec["differences"][i] if i is not None else np.nan
                                                             for i in pick]))
    for encoder in experiments.ENCODERS:
        panel = dict(eligible=np.array([dev_eligible[d] for d in calendar_dates]),
                     quotas=np.array([[dev_quota[encoder, seed][d] for d in calendar_dates]
                                      for seed in scale["seeds"]]))
        for kind in ("risk", "MAE"):
            endpoint = f"H6-{kind}-{tag(encoder)}"
            if endpoint in aligned:
                aligned[endpoint]["coverage"] = panel
    designed = power.family(aligned, seasons=np.array(calendar_dates) % 4, planned=power.PLANNED["quarterly"],
                            block=evaluation.BLOCK_QUARTERS, period=4, trials=power_trials, reps=power_reps,
                            estimate=power_trials >= power.TRIALS, family_size=len(expected)) if aligned else {}
    rows = significance.primary(inputs, reps=scale["reps"], hypothesis="H6", experiment="E7", family="H",
                                power=designed, expected=expected, untestable=untestable,
                                gates={n: gates[e] for e in experiments.ENCODERS for n in
                                       (f"H6-risk-{tag(e)}", f"H6-MAE-{tag(e)}") if e in gates})
    significance.write(out, rows)
    significance.write(out, significance.doubled(inputs, reps=scale["reps"], hypothesis="H6", experiment="E7"),
                       "significance-doubled-block.json")
    significance.write(out, significance.supplementary(supplementary, reps=scale["reps"], hypothesis="H6",
                                                       experiment="E7"), "significance-supplementary.json")
    power.write(out, designed)
    # ---------------------------------------------------------------- report table
    by_name = {r["comparison"]: r for r in rows}
    table, robustness = [], []
    for encoder in experiments.ENCODERS:
        for stratum in STRATA:
            paired = mae[encoder, stratum, "Proposed on rolling roster"]
            peer = mae[encoder, stratum, "Rolling OLS"]
            roster = _roster(peer)
            absent = sorted(set(keys[stratum]) - {(r[1], r[0]) for r in peer})
            reason = (fit_errors[encoder] if not paired else None) or (
                "fewer than eight consecutive quarters at origin" if absent else None)
            robustness.append(dict(encoder=encoder, stratum=stratum, method="Rolling OLS (descriptive)", **roster,
                                   absent=len(absent), excluded=absent, reason=reason,
                                   rolling_u_mae=float(evaluation.aggregate(*zip(*peer))[1].mean()) if peer else None,
                                   proposed_u_mae=float(evaluation.aggregate(*zip(*paired))[1].mean()) if paired else None))
            for method in ("Predecessor", "Proposed", "Observable regression", NO_FLOW, *ABLATIONS.values()):
                e = events.get((encoder, stratum, method), {})
                losses = mae[encoder, stratum, method]
                test = by_name.get(f"H6-risk-{tag(encoder)}") if method == "Proposed" and stratum == "primary" else None
                mae_test = by_name.get(f"H6-MAE-{tag(encoder)}") if method == "Proposed" and stratum == "primary" else None
                proposed = events.get((encoder, stratum, "Proposed"), {})
                eligible = e.get("eligible", proposed.get("eligible", 0))
                table.append(dict(
                    method=method, encoder=encoder, stratum=stratum, **_roster(losses),
                    reference="fixed training-only OLS",
                    descriptive=method in (NO_FLOW, *ABLATIONS.values()),
                    direction_scored=e.get("direction_scored"), direction_unknown=e.get("direction_unknown"),
                    direction_correct=e.get("direction_correct"),
                    direction_accuracy=e["direction_correct"] / e["direction_scored"] if e.get("direction_scored") else None,
                    matched=e.get("matched"), coverage=(e["matched"] / eligible) if e.get("matched") is not None
                    and eligible else None,
                    reversals=e.get("reversals"), erasures=e.get("erasures"), unknown=e.get("unknown"),
                    unmatched=e.get("unmatched"), shared=(proposed if method == "Predecessor" else e).get("shared"),
                    zero_correction_share=(e["zero"] / e["rows"]) if e.get("rows") else None,
                    out_of_box=e.get("out_of_box"),
                    u_mae=float(evaluation.aggregate(*zip(*losses))[1].mean()) if losses else None,
                    upper=None if test is None else dict(risk=test.get("upper_one_sided"),
                                                         mae=(mae_test or {}).get("upper_one_sided")),
                    decision=None if test is None else dict(risk=test["verdict"], mae=(mae_test or {}).get("verdict")),
                    effective_parameters=effective.get((encoder, method)),
                    parameters=params.get((encoder, method)) if method != "Observable regression" else
                    int(ctx["beta"].numel())))
    verdicts = {r["comparison"]: r["verdict"] for r in rows}
    labels = list(verdicts.values())
    joint_h6 = ("supported" if labels and all(v == "supported" for v in labels) else
                "refuted" if "not_supported" in labels else
                "partially supported" if "supported" in labels else "inconclusive")
    summary = dict(experiment="E7", scale=scale["label"], family="H", lane="D", comparisons=len(rows),
                   verdicts=verdicts, joint_H6=joint_h6,
                   joint_H6_note="D is retrospective development; it never receives a prospective verdict (v04)",
                   coverage={e: dict(passed=g[0], reason=g[1]) for e, g in gates.items()},
                   power={n: r["status"] for n, r in designed.items()}, ols_reference="fixed training-only OLS",
                   ols_windows=len(fixed_roster), ols_absent=len(set(keys["primary"]) - fixed_roster),
                   reps=scale["reps"], seed=evaluation.SEED,
                   fits=sum(r["status"] == "ok" for r in record.record["runs"]),
                   failed_fits=sum(r["status"] == "failed" for r in record.record["runs"]))
    experiments.publish(out / "tables/counts.json", table)
    experiments.publish(out / "tables/rolling-ols.json", robustness)
    experiments.publish(out / "tables/sensitivities.json", sensitivities)
    experiments.publish(out / "tables/coverage.json",
                        {e: events[e, "primary", "coverage_checks"] for e in experiments.ENCODERS})
    experiments.publish(out / "illustrative/pairs.json", illustrative)
    significance.history(out, "e7", logs)
    experiments.publish(out / "tables/loss-trajectory.json", significance.loss_trajectory(
        logs, ("loss_point", "loss_endpoint", "loss_embedding", "loss")))
    strata.record(out, ctx["strata"])
    record.splits({k: keys[k] for k in ("train", "val", "primary", "b2", "later", "natural")})
    record.calendar(linked.calendar(ctx))
    record.masks(ctx["masks"])
    record.controls(["v3 re-estimated, calibrated box (primary, AdamW)", "v3 fixed band (sensitivity, AdamW)",
                     "v3 archived mixture (historical check, Adam)", "v3 frozen masked effect (sensitivity)",
                     NO_FLOW, *ABLATIONS.values(),
                     "observable OLS (training partition only)", "rolling OLS (descriptive robustness only)"])
    record.abstention("every abstention keeps its anchor-only prediction in the U MAE denominator")
    record.write()
    experiments.publish(out / "summary.json", summary)
    return summary


def _sensitivity(encoder, seed, label, d, new, old, m, rows):
    """Matched counts and date-weighted errors; re-rank after dropping repeated masks."""
    groups = _matched_groups(d, new, old, rows, m)
    matched = sum(g["quota"] for g in groups)
    out = []
    for arm, result, count in (("Proposed", new, "new_retracted_high"), ("Predecessor", old, "old_retracted_low")):
        errors = np.abs(result["pred"][:, 2] - d["y"].numpy()[:, 2])
        _, values = evaluation.aggregate(*zip(*[(d["keys"][i][1], d["keys"][i][0], seed, i % m, errors[i])
                                               for i in rows]))
        out.append(dict(encoder=encoder, seed=seed, sensitivity=label, stratum="primary", arm=arm,
                        matched=matched, decisions=len(rows), U_MAE=float(values.mean()),
                        retraction_rate=sum(g[count] for g in groups) / matched if matched else None))
    return out


def _illustrate(encoder, d, m, examples, rolling, full_rolling, clean):
    """All paired seeds on the same first window and first v4 reversal/erasure (if any)."""
    valid = d["valid"].numpy() & d["known"].numpy()
    order = sorted(np.flatnonzero(valid), key=lambda i: (d["keys"][i][1], d["keys"][i][0], i % m))
    first = linked.first_pair(d)
    flip = next((i for i in order for _, new, _, _, _ in examples if abs(new["correction"][i]) > TOL
                 and retraction.outcome(new["correction"][i], float(new["effect"][i])) in ("flip", "erased")), None)

    def row(i, new, comparators, complete):
        if i is None:
            return None
        country, q = d["keys"][i]
        rates = releases.linked_rates(t.tensor(releases.history(clean, [(country, q)])[0]))
        forecasts = {"Proposed": new["pred"][i].tolist(), "Observable OLS": d["base"][i].tolist(),
                     **{name: values["pred"][i].tolist() for name, values in comparators.items()}}
        if np.isfinite(rolling[i]).all():
            forecasts["Rolling OLS"] = rolling[i].tolist()
        j = i // m  # One complete release per origin, after m ordered masked rows.
        complete_forecasts = {name: values[j].tolist() for name, values in complete.items()}
        if np.isfinite(full_rolling[j]).all():
            complete_forecasts["Rolling OLS"] = full_rolling[j].tolist()
        return dict(country=country, quarter=strata.quarter_label(q), mask=int(i % m),
                    history=[dict(quarter=strata.quarter_label(lag), rates=r.tolist())
                             for lag, r in zip(range(q - 4, q - 1), rates)],
                    visible=np.where(np.isfinite(d["shown"][i]), d["shown"][i], None).tolist(),
                    target=d["y"][i].tolist(), anchor=d["base"][i].tolist(), forecasts=forecasts,
                    complete_anchor=complete_forecasts["Observable OLS"], complete_forecasts=complete_forecasts,
                    observable_regression_U=float(d["base"][i, 2]),
                    rolling_ols_U=float(rolling[i, 2]) if np.isfinite(rolling[i, 2]) else None,
                    predecessor_correction=float(comparators["Predecessor"]["correction"][i]),
                    predecessor_complete=float(comparators["Predecessor"]["effect"][i]),
                    cycle_low=float(d["lo"][i]), cycle_high=float(d["hi"][i]), measured_cycle=float(d["truth"][i]),
                    response_low=float(new["lo"][i]), response_high=float(new["hi"][i]),
                    released_correction=float(new["correction"][i]), complete_response=float(new["effect"][i]),
                    anchor_U=float(d["base"][i, 2]), forecast_U=float(new["pred"][i, 2]), actual_U=float(d["y"][i, 2]))
    return [dict(encoder=encoder, seed=seed, witness=witness, earliest_pair=row(first, new, comparators, complete),
                 first_reversal_or_erasure=row(flip, new, comparators, complete))
            for seed, new, comparators, witness, complete in examples]
