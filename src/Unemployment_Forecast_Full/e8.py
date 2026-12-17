"""E8 at full scale: linked accounting and the training intervention (protocol v04).

The control ladder on common eligible linked windows: the previous same
quarter, the dynamic regression with SARIMA errors (only where the origin has
eight quarters in its current segment, i.e. on the balanced B2 dates, never
replaced by OLS), the observable OLS anchor, the four variants of the same
neural outputs (free, nonlinear post, immutable U, exact training), the
fixed-U training sensitivity, the decoder-only equality check and the
published v4 decoder with its unclosed output, its post-projection and the
fixed-anchor training sensitivity ("it adds an E gradient through U while the P
and raw E regression channels are fixed").

Family J spans E8 and E9 (v04 Inference: "Family J: J1 and J2 together"); its
Holm adjustment needs every comparison, so this step writes the per-date
inputs of its six comparisons and their design power to
`family-j-inputs.json`, and E9 tests the family. The arm table carries each
arm's one-sided upper bounds versus free and versus post, which Holm does not
move.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch as t

from Unemployment_Forecast import accounting, baselines, evaluation, joint, releases
from Unemployment_Forecast_Benchmark import experiments

from Unemployment_Forecast_Full import linked, manifest, power, significance, strata

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v04.md",
    "sections": ["E8"],
    "experiments": ["E8"],
    "invariants": ["fixed_anchor_sensitivity_adds_the_employment_error",
                   "channel_log_splits_the_triplet_loss_without_changing_the_fit"],
}

#: Comparisons of family J that E9 adds: one national network family and the protected regression.
FAMILY_J_SIZE = 10
NEURAL = ("Free", "Nonlinear post", "Immutable U", "Exact training", "Fixed-U training", "Decoder only",
          "Published v4", "Unclosed v4", "v4 post", "Fixed-anchor training")
CONTROLS = ("Previous same quarter", "SARIMA regression", "Observable OLS")
STRATA = ("primary", "b2", "later")


def tag(encoder):
    return encoder.upper() if encoder == "gru" else encoder


def _matched(d, masked, beta):
    """Append the accounting design without changing the published structural model's inputs."""
    # baselines.inputs supplies three historical tokens, mask-aware carry, release flags and season.
    # Its decoded base replaces E; keep the untouched regression channels for the paired heads.
    matched = dict(x=masked["x"], country=d["country"][d["index"]], base=masked["ref"] + masked["design"] @ beta)
    if "y" in d:
        matched["y"] = d["y"]
    visible, previous = masked["visible"], masked["previous"]
    filled = t.where(visible.isnan(), previous, visible)
    carry = t.where(masked["active"][:, None, None], filled, previous)
    return dict(d, matched=matched, carry=releases.linked_rates(carry).numpy())


def batch(ctx, stratum):
    """Matched and structural inputs for the same ordered country, quarter and mask rows."""
    keys = ctx["keys"][stratum]
    if not keys:
        return None
    d, masked = linked._aligned(ctx, keys, linked.MODES[stratum], ctx["band"])
    return _matched(d, masked, ctx["beta"])


def controls(clean, d):
    """Use history through q-2 plus the observable q-1 carry, not its hidden completion."""
    ols = d["matched"]["base"].numpy()
    seasonal, sarima = np.full_like(ols, np.nan), np.full_like(ols, np.nan)
    rows = defaultdict(list)
    for i, key in enumerate(d["keys"]):
        rows[key].append(i)
    for (country, q), indices in rows.items():
        history = {(c, k): v for (c, k), v in clean.items() if c == country and k < q - 1}
        prefix = experiments._linked_series(history, country)
        seasonal[indices] = baselines.seasonal_persistence(prefix, q, 4)
        if not all(k in prefix for k in range(q - strata.MIN_SEGMENT, q - 1)):
            continue
        # Repeated templates and incompatible releases can produce the same observable triplet.
        # Fit once per distinct carry at this origin; retain every row and its original weight.
        cache = {}
        for i in indices:
            current = d["carry"][i]
            key = tuple(current)
            if key not in cache:
                series = {**prefix, q - 1: (current, False)}
                cache[key] = baselines.sarima_regression(series, q, 4, min_length=strata.MIN_SEGMENT)
            sarima[i] = cache[key]
    return {"Previous same quarter": seasonal, "SARIMA regression": sarima, "Observable OLS": ols}


def fit_linked(run, train, val, encoder, arm, seed, epochs):
    countries = len(joint.IDS)

    def call():
        net, chosen, log = accounting.fit(train, val, encoder, arm, seed, countries, epochs, channels=True)
        return net, chosen, [dict(model=f"{arm}-{encoder}", seed=seed, **row) for row in log]
    return run.fit(f"linked-{arm}-{encoder}-{seed}", call, encoder=encoder, arm=f"linked-{arm}", seed=seed,
                   model=lambda r: r[0], selected=lambda r: r[1], log=lambda r: r[2])


def fit_anchor(run, train, val, encoder, seed, epochs):
    """The fixed-anchor training sensitivity: the structural model plus the identity's employment error."""
    def call():
        log = []
        net, chosen = joint.fit(train, val, encoder, "joint", seed, epochs, log=log, employment=True)
        return net, chosen, [dict(model=f"fixed-anchor-{encoder}", seed=seed, **row) for row in log]
    return run.fit(f"fixed-anchor-{encoder}-{seed}", call, encoder=encoder, arm="v4-fixed-anchor", seed=seed,
                   model=lambda r: r[0], selected=lambda r: r[1], log=lambda r: r[2])


def neural(d, nets):
    """Matched arms see the same raw anchor; the published decoder keeps its own inputs."""
    ex = d["matched"]
    with t.no_grad():
        free = accounting.forecast(nets["free"], ex, "free").numpy()
        out = {"Free": free, "Nonlinear post": accounting.reconcile(free), "Immutable U": accounting.close(free, free[:, 2]),
               "Exact training": accounting.forecast(nets["exact"], ex, "exact").numpy(),
               "Fixed-U training": accounting.forecast(nets["fixed_u"], ex, "fixed_u").numpy(),
               "Decoder only": accounting.decoder_only(free)}
        if nets.get("v4") is not None:
            delta = joint.decision(d, *nets["v4"](d))
            out["Published v4"] = joint.forecast(d, delta).numpy()
            out["Unclosed v4"] = accounting.decode(ex["base"], delta, "unclosed").numpy()
            out["v4 post"] = accounting.reconcile(out["Unclosed v4"])
        if nets.get("anchor") is not None:
            delta = joint.decision(d, *nets["anchor"](d))
            out["Fixed-anchor training"] = accounting.decode(ex["base"], delta).numpy()
    return out


def _per_date(keys, seeds, values, rows=None):
    """Loss per date (masks, then countries, then seeds); `values[s]` is one array per seed."""
    rows = range(len(keys)) if rows is None else rows
    entries = [(keys[i][1], keys[i][0], s, i, float(values[s][i])) for s in range(len(values)) for i in rows]
    if not entries:
        return [], np.array([])
    return evaluation.aggregate(*zip(*entries))


def metrics(name, keys, preds, y, free=None, rows=None):
    """One arm table row; `preds` is a list of per-seed triplet arrays."""
    rows = list(range(len(keys))) if rows is None else rows
    if not rows or not preds:
        return dict(arm=name, origins=0, P_MAE=None, E_MAE=None, U_MAE=None, violation_share=None, mean_gap=None,
                    max_change=None)
    err = [np.abs(p - y) for p in preds]
    per = {c: _per_date(keys, None, [e[:, k] for e in err], rows)[1] for k, c in enumerate("PEU")}
    gaps = [accounting.gap(p) for p in preds]
    change = None
    if free is not None:
        change = {c: float(max(np.abs(p[rows, k] - f[rows, k]).max() for p, f in zip(preds, free)))
                  for k, c in enumerate("PEU")}
    return dict(arm=name, origins=len({keys[i] for i in rows}), P_MAE=float(per["P"].mean()),
                E_MAE=float(per["E"].mean()), U_MAE=float(per["U"].mean()),
                violation_share=float(_per_date(keys, None, [g > accounting.TOLERANCE for g in gaps], rows)[1].mean()),
                mean_gap=float(_per_date(keys, None, gaps, rows)[1].mean()), max_change=change)


def _difference(keys, a, b, rows=None, kind="U"):
    """Per-date paired difference a - b of U absolute error (`kind="U"`) or of the violation indicator."""
    if kind == "violation":
        va = [(accounting.gap(p) > accounting.TOLERANCE).astype(float) for p in a]
        vb = [(accounting.gap(p) > accounting.TOLERANCE).astype(float) for p in b]
    else:
        va, vb = a, b
    dates, x = _per_date(keys, None, va, rows)
    _, z = _per_date(keys, None, vb, rows)
    return dates, x - z


def run(out, scale=None, source=None, power_trials=power.TRIALS, power_reps=evaluation.REPETITIONS):
    out = Path(out)
    scale = {**experiments.FULL, **(scale or {})}
    record = manifest.Run("E8", out, scale)
    ctx = linked.setup(source, scale)
    record.inputs(releases=ctx["source"])
    keys = ctx["keys"]
    train, val = batch(ctx, "train"), batch(ctx, "val")
    tr, va = train["matched"], val["matched"]
    batches = {s: batch(ctx, s) for s in ("primary", "later", "dev")}
    m = len(ctx["masks"])
    ladder = {}
    for stratum in ("primary", "later"):
        d = batches[stratum]
        if d is None:
            continue
        ladder[stratum] = controls(ctx["clean"], d)
        for name, matrix in ladder[stratum].items():
            record.predictions(f"{name.replace(' ', '-')}-{stratum}", [(*k, i % m) for i, k in enumerate(d["keys"])],
                               matrix, target=d["y"].numpy(), source=name, fmt="npz")
    b2 = set(keys["b2"])
    replay = {name: _matched(d, old, ctx["beta"]) for name, d, old in linked.sensitivity_batches(ctx)}
    toy, masked, _ = linked.witness(ctx)
    toy = _matched(toy, masked, ctx["beta"])
    preds = defaultdict(lambda: defaultdict(list))    # (encoder, stratum) -> arm -> [per seed]
    logs, failed, illustrative = [], [], []
    for encoder in experiments.ENCODERS:
        for seed in scale["seeds"]:
            nets = {}
            for arm in accounting.ARMS:
                fitted = fit_linked(record, tr, va, encoder, arm, seed, scale["epochs"])
                nets[arm] = None if fitted is None else fitted[0]
                logs += [] if fitted is None else fitted[2]
            for label, fitted in (("v4", linked.fit_v4(record, train, val, encoder, seed, scale["epochs"])),
                                  ("anchor", fit_anchor(record, dict(train, base=tr["base"]), dict(val, base=va["base"]),
                                                        encoder, seed, scale["epochs"]))):
                nets[label] = None if fitted is None else fitted[0]
                logs += [] if fitted is None else fitted[2]
            if any(nets[a] is None for a in accounting.ARMS):
                failed.append(f"{encoder} seed {seed}")
                continue
            for stratum, d in batches.items():
                if d is None:
                    continue
                variants = neural(d, nets)
                for arm, matrix in variants.items():
                    preds[encoder, stratum][arm].append(matrix)
                    if stratum != "dev":
                        record.predictions(f"{arm.replace(' ', '-')}-{encoder}-{seed}-{stratum}",
                                           [(*k, i % m) for i, k in enumerate(d["keys"])], matrix,
                                           target=d["y"].numpy(), source=f"{encoder}-{seed}", fmt="npz")
                if stratum == "primary":   # every paired seed path (v04: the seed range, not a CI)
                    example = _illustrate(encoder, d, variants, ladder[stratum], ctx)
                    projection = neural(toy, nets)
                    projection["Observable OLS"] = toy["matched"]["base"].numpy()
                    if example is not None:
                        illustrative.append(dict(example, seed=seed, witness=linked.witness_record(toy, projection)))
                    for name, replay_batch in replay.items():
                        for arm, matrix in neural(replay_batch, nets).items():
                            preds[encoder, name][arm].append(matrix)
    # ---------------------------------------------------------------- arm table, J inputs, descriptive rows
    table, comparisons, supplementary, dev_specs = [], [], {}, {}
    decoder_gap = 0.0
    sensitivities = []
    for encoder in experiments.ENCODERS:
        for stratum in ("primary", "later", "dev"):
            d = batches[stratum]
            p = preds.get((encoder, stratum))
            if d is None or not p:
                continue
            k, y = d["keys"], d["y"].numpy()
            decoder_gap = max([decoder_gap] + [float(np.abs(a[:, 2] - b[:, 2]).max())
                                               for a, b in zip(p["Decoder only"], p["Free"])])
            seeds_n = len(p["Free"])
            control = ladder.get(stratum, {})
            available = {name: np.flatnonzero(np.isfinite(matrix).all(axis=1)).tolist()
                         for name, matrix in control.items()}
            subsets = {stratum: list(range(len(k)))}
            if stratum == "primary":
                subsets["b2"] = [i for i, key in enumerate(k) if key in b2]
                for name, replay_batch in {"distinct-template": d, **replay}.items():
                    distinct = name == "distinct-template"
                    subset = linked.distinct_rows(ctx["masks"], k) if distinct else None
                    matrices = dict(p if distinct else preds[encoder, name])
                    matrices["Observable OLS"] = [replay_batch["matched"]["base"].numpy()]
                    for arm, values in matrices.items():
                        row = metrics(arm, k, values, y, rows=subset)
                        sensitivities.append(dict(row, encoder=encoder, stratum="primary", sensitivity=name,
                                                  seeds=len(values)))
            for sub, rows in subsets.items():
                if stratum == "dev":
                    continue
                for arm in NEURAL:
                    if arm in p:
                        row = metrics(arm, k, p[arm], y, p["Free"], rows)
                        for rival, label in (("Free", "upper_vs_free"), ("Nonlinear post", "upper_vs_post")):
                            if arm == rival or not rows:
                                row[label] = None
                                continue
                            _, diff = _difference(k, [np.abs(a[:, 2] - y[:, 2]) for a in p[arm]],
                                                  [np.abs(a[:, 2] - y[:, 2]) for a in p[rival]], rows)
                            row[label] = evaluation.paired_test(diff, evaluation.MARGIN, block=evaluation.BLOCK_QUARTERS,
                                                                reps=scale["reps"], seed=evaluation.SEED)["upper"]
                        table.append(dict(row, encoder=encoder, stratum=sub, seeds=seeds_n))
                for name in CONTROLS:
                    if name == "SARIMA regression" and sub == "primary":
                        continue  # Show this control beside its B2 peers only; later is a separate calendar.
                    included = set(available[name])
                    ok = [i for i in rows if i in included]
                    table.append(dict(metrics(name, k, [control[name]], y, None, ok), encoder=encoder, stratum=sub,
                                      seeds=1, upper_vs_free=None, upper_vs_post=None))
            # Family J (E8 part) and its descriptive companions, on the primary stratum.
            if stratum in ("primary", "dev"):
                err = {arm: [np.abs(a[:, 2] - y[:, 2]) for a in p[arm]] for arm in p}
                j = {f"J1-{tag(encoder)}-violation-vs-free": (_difference(k, p["Exact training"], p["Free"],
                                                                           kind="violation"), 0.0),
                     f"J1-{tag(encoder)}-MAE-U-vs-free": (_difference(k, err["Exact training"], err["Free"]),
                                                          evaluation.MARGIN),
                     f"J1-{tag(encoder)}-MAE-U-vs-post": (_difference(k, err["Exact training"], err["Nonlinear post"]),
                                                          evaluation.MARGIN)}
                if stratum == "primary":
                    for name, ((dates, diff), boundary) in j.items():
                        comparisons.append(dict(comparison=name, hypothesis="J1", experiment="E8",
                                                dates=[int(x) for x in dates], difference=diff.tolist(),
                                                boundary=boundary, block=evaluation.BLOCK_QUARTERS,
                                                effect_size_name="violation-share difference, exact minus free"
                                                if "violation" in name else "U MAE difference (pp)"))
                    rival_rows = {
                        "vs-fixed-U": ("Immutable U", None), "vs-fixed-U-training": ("Fixed-U training", None),
                        "vs-seasonal": ("Previous same quarter", available["Previous same quarter"]),
                        "vs-SARIMA-B2": ("SARIMA regression", [i for i in available["SARIMA regression"]
                                                               if k[i] in b2]),
                        "vs-OLS": ("Observable OLS", None)}
                    for suffix, (rival, ok) in rival_rows.items():
                        if rival in p:
                            other = err[rival]
                        else:
                            matrix = control[rival]
                            other = [np.abs(matrix[:, 2] - y[:, 2])] * len(err["Exact training"])
                        if ok is not None and not ok:
                            continue
                        dates, diff = _difference(k, err["Exact training"], other, ok)
                        supplementary[f"J1-{tag(encoder)}-MAE-U-{suffix}"] = dict(
                            difference=diff, boundary=evaluation.MARGIN, block=evaluation.BLOCK_QUARTERS,
                            effect_size_name=f"U MAE difference, exact training minus {rival} (pp)")
                    dates, diff = _difference(k, p["Exact training"], p["Nonlinear post"], kind="violation")
                    supplementary[f"J1-{tag(encoder)}-violation-vs-post"] = dict(
                        difference=diff, boundary=0.0, block=evaluation.BLOCK_QUARTERS,
                        effect_size_name="violation-share difference, exact minus post (equal zeros are a tie)")
                    if "Fixed-anchor training" in err and "Published v4" in err:
                        dates, diff = _difference(k, err["Fixed-anchor training"], err["Published v4"])
                        supplementary[f"J1-{tag(encoder)}-MAE-U-fixed-anchor-vs-published"] = dict(
                            difference=diff, boundary=evaluation.MARGIN, block=evaluation.BLOCK_QUARTERS,
                            effect_size_name="U MAE difference, fixed-anchor training minus published v4 (pp)")
                else:
                    free_rate = float(np.mean([(accounting.gap(a) > accounting.TOLERANCE).mean() for a in p["Free"]]))
                    for name, ((dates, diff), boundary) in j.items():
                        spec = dict(kind="mean", differences=diff, dates=[int(x) for x in dates], boundary=boundary,
                                    alternative=power.ALTERNATIVES["violation" if "violation" in name else "mae_excess"])
                        if "violation" in name:
                            spec["baseline"] = free_rate
                        dev_specs[name] = spec
    designed = {}
    if dev_specs:
        calendar_dates = sorted({x for s in dev_specs.values() for x in s["dates"]})
        aligned = {}
        for name, spec in dev_specs.items():
            position = {x: i for i, x in enumerate(spec["dates"])}
            aligned[name] = dict(spec, differences=np.array([spec["differences"][position[x]] if x in position
                                                             else np.nan for x in calendar_dates]))
        designed = power.family(aligned, seasons=np.array(calendar_dates) % 4, planned=power.PLANNED["quarterly"],
                                block=evaluation.BLOCK_QUARTERS, period=4, trials=power_trials, reps=power_reps,
                                estimate=power_trials >= power.TRIALS, family_size=FAMILY_J_SIZE)
    significance.write(out, significance.supplementary(supplementary, reps=scale["reps"], hypothesis="J1",
                                                       experiment="E8"), "significance-supplementary.json")
    power.write(out, designed)
    experiments.publish(out / "family-j-inputs.json", dict(family="J", size=FAMILY_J_SIZE, comparisons=comparisons,
                                                           power=designed, reps=scale["reps"], seed=evaluation.SEED))
    b2_excluded = sorted({r["calendar_key"].split(" ", 1)[1] for r in ctx["strata"]["excluded"]
                          if r.get("stratum") == "b2"})
    summary = dict(experiment="E8", scale=scale["label"], family="J", family_completed_in="E9", lane="D",
                   comparisons=len(comparisons), decoder_only_U_equal=bool(decoder_gap <= 1e-9),
                   decoder_only_max_U_gap=decoder_gap, failed=failed, b2_origins=len(keys["b2"]),
                   b2_excluded_dates=b2_excluded, power={n: r["status"] for n, r in designed.items()},
                   fits=sum(r["status"] == "ok" for r in record.record["runs"]),
                   failed_fits=sum(r["status"] == "failed" for r in record.record["runs"]), reps=scale["reps"])
    experiments.publish(out / "tables/arms.json", table)
    experiments.publish(out / "tables/sensitivities.json", sensitivities)
    experiments.publish(out / "illustrative/window.json", illustrative)
    significance.history(out, "e8", logs)
    experiments.publish(out / "tables/loss-trajectory.json", significance.loss_trajectory(
        logs, ("loss_P", "loss_E", "loss_U", "loss_data", "loss_point", "loss_endpoint", "loss_employment", "loss")))
    strata.record(out, ctx["strata"])
    record.splits({k: keys[k] for k in ("train", "val", "primary", "b2", "later")})
    record.calendar(linked.calendar(ctx))
    record.masks(ctx["masks"])
    record.controls(list(CONTROLS) + ["decoder-only substitution (algebraic check)", "nonlinear projection",
                                      "fixed-U projection", "fixed-anchor training sensitivity"])
    record.abstention("a method that issues no structural claim has an undefined retraction rate")
    record.write()
    experiments.publish(out / "summary.json", summary)
    return summary


def _illustrate(encoder, d, variants, ladder, ctx):
    """The first eligible window under every variant, with its displacement from the free triplet."""
    i = linked.first_pair(d)
    if i is None:
        return None
    country, q = d["keys"][i]
    observed = releases.history(ctx["clean"], [(country, q)])[0]
    rates = releases.linked_rates(t.as_tensor(observed)).numpy()
    history = [dict(quarter=strata.quarter_label(q - 4 + j), rates=row.tolist())
               for j, row in enumerate([*rates, d["carry"][i]])]
    controls = {name: values[i].tolist() if np.isfinite(values[i]).all() else None for name, values in ladder.items()}
    free = variants["Free"][i]
    return dict(encoder=encoder, country=country, quarter=strata.quarter_label(q), row=int(i),
                mask=int(i % len(ctx["masks"])), history=history, controls=controls,
                release_mask=np.isnan(d["shown"][i]).tolist(), actual=d["y"][i].tolist(),
                anchor=controls["Observable OLS"], published_anchor=d["base"][i].tolist(),
                variants={arm: dict(triplet=m[i].tolist(), displacement=(m[i] - free).tolist(),
                                    gap=float(accounting.gap(m[i:i + 1])[0])) for arm, m in variants.items()})
