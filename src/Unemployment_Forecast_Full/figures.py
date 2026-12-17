"""Figures of v04's declared illustrative results, drawn only from the raw material the runs recorded.

`plan(results)` lists each figure with the recorded file it is drawn from; it
needs no plotting library. `draw(results, out)` draws them with the kit's
`ps_figures` (copied unmodified into `Unemployment_Forecast_Benchmark`) and
saves each PDF under `out` (the product's `Results/figures/` by default).
matplotlib is the optional `figures` extra of this repository; without it
`draw` says so and draws nothing.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v04.md",
    "sections": ["E5", "E6", "E7", "E8", "E9"],
    "experiments": ["E5", "E6", "E7", "E8", "E9"],
    "invariants": ["figure_plan_names_every_declared_artefact"],
}

WIDTH = 0.8   # printed fraction of \textwidth; the same value goes to `paper_cli.py place`


def _read(path):
    return json.loads(Path(path).read_text())


def plan(results):
    """Every figure the recorded raw material supports: dicts of figure, source (relative), kind and key."""
    results = Path(results)
    items = []

    def add(figure, source, kind, key=None):
        if (results / source).is_file():
            items.append(dict(figure=figure, source=source, kind=kind, key=key))

    if (results / "e5/illustrative/envelopes.json").is_file():
        for row in _read(results / "e5/illustrative/envelopes.json"):
            name = row["case"] if row["case"] == "interior_total" else "first-real"
            add(f"e5-envelope-{name}", "e5/illustrative/envelopes.json", "envelope", row["case"])
    if (results / "e6/illustrative/disclosures.json").is_file():
        data = _read(results / "e6/illustrative/disclosures.json")
        for fit in data["fits"]:
            for index, case in enumerate(fit["cases"]):
                suffix = {"first out-of-box": "-outside", "jury witness": "-witness"}.get(case["label"], "")
                for kind in ("disclosure", "cycle", "response", "terms"):
                    add(f"e6-{kind}-{fit['encoder']}-{fit['seed']}{suffix}", "e6/illustrative/disclosures.json",
                        kind, [fit["encoder"], fit["seed"], index])
        add("e6-interior-extremum", "e6/illustrative/disclosures.json", "interior")
    for name, source, kind in (("e7-pair", "e7/illustrative/pairs.json", "pair"),
                               ("e8-window", "e8/illustrative/window.json", "window")):
        if (results / source).is_file():
            rows = _read(results / source)
            for encoder in sorted({r["encoder"] for r in rows}):
                mine = [r for r in rows if r["encoder"] == encoder]
                if kind == "window" or any(r["earliest_pair"] for r in mine):
                    add(f"{name}-{encoder}", source, kind, encoder)
                    add(f"{name}-forecast-{encoder}", source, f"{kind}-forecast", encoder)
                if kind == "pair" and any(r["first_reversal_or_erasure"] for r in mine):
                    add(f"e7-retraction-{encoder}", source, "retraction", encoder)
                    add(f"e7-retraction-forecast-{encoder}", source, "retraction-forecast", encoder)
                if any(r.get("witness") for r in mine):
                    add(f"{name}-witness-{encoder}", source, "witness", encoder)
    for e in ("e7", "e8", "e9"):
        source = f"{e}/history-{e}.json"
        if (results / source).is_file() and _read(results / source):
            add(f"{e}-loss-terms", source, "loss")
    if (results / "e9/illustrative/origins.json").is_file():
        data = _read(results / "e9/illustrative/origins.json")
        origins = {}
        for key, suffix, label in (("first_origin", "first", "First evaluation origin"),
                                   ("first_post_break_origin", "post-break", "First eligible post-break origin")):
            if data.get(key):
                month = data[key]["month"]
                if month not in origins:
                    origins[month] = dict(figure=f"e9-origin-{suffix}", source="e9/illustrative/origins.json",
                                          kind="origin", key=key, labels=[])
                origins[month]["labels"].append(label)
        items.extend(origins.values())
    return items


def _loss(ax, rows, ps):
    models = sorted({r["model"] for r in rows})
    model = next((m for m in models if m.startswith(("v4-", "exact-", "exact"))), models[0])
    mine = [r for r in rows if r["model"] == model]
    epochs = sorted({r["epoch"] for r in mine})
    names = [k for k in ("loss_point", "loss_endpoint", "loss_embedding", "loss_employment", "loss_P", "loss_E",
                         "loss_U") if k in mine[0]]
    total = "loss" if "loss" in mine[0] else "loss_data"
    terms = {n: [float(np.mean([r[n] for r in mine if r["epoch"] == e])) for e in epochs] for n in names}
    terms["total"] = [float(np.mean([r[total] for r in mine if r["epoch"] == e])) for e in epochs]
    ps.loss_terms_plot(ax, epochs, terms, log=False)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(f"Loss ({model}, mean over seeds)")


def _paths(rows, values):
    """Keep the seed id as the pairing key. Repeat deterministic references only once."""
    fixed = {"Observable OLS", "Rolling OLS", "No structural flow", "Previous same quarter", "SARIMA regression"}
    paths = {}
    for row in rows:
        for name, triplet in values(row).items():
            if triplet is not None:
                paths.setdefault(name, {})[None if name in fixed else row["seed"]] = triplet
    return paths


def _national(row):
    paths = {name: {None: value} for name, value in row["forecasts"].items()}
    for name, values in row.get("seed_forecasts", {}).items():
        paths[name] = {v["seed"]: v["triplet"] for v in values}
    changes = {}
    for name in ("Immutable-U forecast", "Reconciled forecast"):
        if name in paths and "Free network" in paths:
            changes[name] = {seed: np.subtract(value, paths["Free network"][seed])
                             for seed, value in paths[name].items() if seed in paths["Free network"]}
    return paths, changes


def _history(ax, row, channels, ps):
    """One step ahead: the last linked E7 input is at q-2, not q-1."""
    history = row["history"]
    n = len(history)
    end = -1 if "complete_forecasts" in row else 0
    target = row.get("target", row.get("actual", row.get("reference")))
    series = {"PEU"[c]: [h["rates"][c] for h in history] for c in channels}
    ps.line_plot(ax, range(end - n, end), series)
    for index, c in enumerate(channels):
        ax.plot(0, target[c], "x", color=f"C{index}")
    ax.set_ylabel("History (%)")
    if "quarter" in row:
        ax.set_xlabel(f"Quarters from {row['country']} {row['quarter']} · mask {row['mask']}")
    return target


def _compare(ax, methods, paths, seeds, channel, label, target, show_names):
    """One-step forecasts: dots are individual fits, whiskers their observed min/max, not CIs."""
    if target is not None:
        ax.axvline(target, color="0.4", linestyle=":", label="Target")
    for i, name in enumerate(methods):
        values = [v[channel] for seed, v in paths.get(name, {}).items() if seed is not None]
        if len(values) > 1:
            ax.plot([min(values), max(values)], [i, i], color="0.55", linewidth=2, label="Seed range")
    for j, seed in enumerate([None, *seeds]):
        points = [(paths[name][seed][channel], i) for i, name in enumerate(methods) if seed in paths.get(name, {})]
        if points:
            x, y = zip(*points)
            # Offset coincident estimates vertically only; each x coordinate is the recorded value.
            offset = 0 if seed is None else (j - (len(seeds) + 1) / 2) * .12
            marker = "D" if seed is None else ("o", "x", "+", "^", "s")[(j - 1) % 5]
            ax.plot(x, np.asarray(y) + offset, marker, color="0.2" if seed is None else f"C{j - 1}",
                    markersize=3.5, label="Point" if seed is None else str(seed))
    ax.set_yticks(range(len(methods)), methods if show_names else [])
    ax.set_ylim(len(methods) - .5, -.5)
    ax.tick_params(axis="x", labelrotation=40)
    ax.set_xlabel(label)


def _panel(ax, columns, ps, *, row=None, labels=(), displacement=False, changes=None):
    """Share one row order and seed key across all rates and both release states."""
    fig = ax.figure
    methods = list(dict.fromkeys(name for _, _, paths in columns for name in paths))
    seeds = sorted({s for _, _, paths in columns for by_seed in paths.values() for s in by_seed if s is not None})
    heights = ([1.9] if row else []) + [max(1.6, .21 * len(methods) + .7)] + ([1.35] if changes else [])
    fig.set_figheight(sum(heights) + .65)
    grid = fig.add_gridspec(len(heights), len(columns), height_ratios=heights)
    target = None
    if row:
        ax.set_subplotspec(grid[0, :])
        target = _history(ax, row, sorted({c for _, c, _ in columns}), ps)
        if labels:
            ax.set_xlabel("\n".join([f"Months from {row['month']}", *labels]))
    handles = {}
    for i, (label, c, paths) in enumerate(columns):
        if i == 0 and not row:
            ax.set_subplotspec(grid[0, 0])
            panel = ax
        else:
            panel = fig.add_subplot(grid[int(bool(row)), i])
        _compare(panel, methods, paths, seeds, c, label, target[c] if target is not None else None, i == 0)
        handles.update({line.get_label(): line for line in panel.lines})
        if changes:
            panel = fig.add_subplot(grid[-1, i])
            _compare(panel, list(changes), changes, seeds, c, f"Δ{'PEU'[c]} (pp)", None, i == 0)
        if (displacement or changes) and i == 1:
            panel.set_xlabel("ΔE (pp)\nFrom free")
    legend = ["Seed range (not CI)" if key == "Seed range" else key for key in handles]
    fig.legend(handles.values(), legend, loc="outside lower center", ncols=4, frameon=False)


def _triplet(paths, displacement=False):
    return [(f"Δ{name} (pp)" if displacement else f"{name} (%)", i, paths) for i, name in enumerate("PEU")]


def _draw(ax, item, results, ps):
    data = _read(Path(results) / item["source"])
    kind = item["kind"]
    if kind == "envelope":
        row = next(r for r in data if r["case"] == item["key"])
        ok = [i for i, f in enumerate(row["feasible"]) if f]
        x = [row["totals"][i] for i in ok]
        ps.line_plot(ax, x, {"Lower envelope": [row["low"][i] for i in ok],
                             "Upper envelope": [row["high"][i] for i in ok]})
        for side, field, marker in (("lower", "low", "v"), ("upper", "high", "^")):
            optimum = row[f"{side}_optimizer"]
            if optimum is not None:
                ax.plot(optimum, row[field][row["totals"].index(optimum)], marker, label=f"{side.title()} optimizer")
        ax.legend()
        ax.set_xlabel("Fixed total (thousands)")
        ax.set_ylabel("Net circulation (pp)")
    elif kind in ("disclosure", "cycle", "response", "terms"):
        encoder, seed, index = item["key"]
        fit = next(f for f in data["fits"] if (f["encoder"], f["seed"]) == (encoder, seed))
        case = fit["cases"][index]
        k = np.asarray(case["curve"]["k"])
        if kind == "disclosure":
            ps.line_plot(ax, k, {"Response d(k)": case["curve"]["response"]})
            ax.axvspan(*case["masked"]["cycle"], alpha=.15, label="Initial interval")
            ax.plot(0., case["zero_cycle"]["response"], "o", label="Zero cycle")
            ax.plot(case["full"]["cycle"], case["full"]["response"], "x", label="Full re-encoding")
            ax.legend()
            ax.set_xlabel("Cycle k (pp)")
            ax.set_ylabel("Response (pp)")
        elif kind == "terms":
            terms = case["terms"]
            ps.line_plot(ax, k, {"Skew coefficient": terms["offset"] + terms["skew_gain"] * k,
                                 **{f"Decay {i + 1}": np.full_like(k, v)
                                    for i, v in enumerate(terms["dissipation"])}})
            ax.set_xlabel("Cycle k (pp)")
            ax.set_ylabel("Latent dynamics coefficients")
        else:
            intervals = [case["masked"][kind]] + [r[kind] for r in case["disclosures"]]
            labels = ["Masked"] + [f"Reveal {i + 1}" for i in range(len(case["disclosures"]))]
            intervals.append([case["full"][kind]] * 2)
            labels.append("Full")
            low, high = np.asarray(intervals).T
            ps.interval_plot(ax, labels, (low + high) / 2, low, high, reference=0.)
            ax.set_xlabel(f"{kind.title()} interval (pp)")
    elif kind == "interior":
        ps.line_plot(ax, data["interior_extremum"]["k"], {"Response d(k)": data["interior_extremum"]["response"]})
        ax.set_xlabel("Cycle k")
        ax.set_ylabel("Response")
    elif kind in ("pair", "retraction", "pair-forecast", "retraction-forecast"):
        field = "earliest_pair" if kind.startswith("pair") else "first_reversal_or_erasure"
        rows = [r for r in data if r["encoder"] == item["key"] and r[field]]
        row = rows[0][field]
        if kind.endswith("-forecast"):
            columns = [(label, 2, _paths(rows, lambda r: r[field][key]))
                       for label, key in (("Partial U (%)", "forecasts"), ("Complete U (%)", "complete_forecasts"))]
            _panel(ax, columns, ps, row=row)
            return
        grid = ax.figure.add_gridspec(2, 1, height_ratios=[1, 2])
        ax.figure.set_figheight(3.6)
        ax.set_subplotspec(grid[0])
        low, high = row["cycle_low"], row["cycle_high"]
        ps.interval_plot(ax, ["Partial"], [(low + high) / 2], [low], [high], reference=0.)
        ax.plot(row["measured_cycle"], 0, "x", color="C3", label="Complete")
        ax.set_xlabel("Cycle (pp)")
        ax.legend()
        response = ax.figure.add_subplot(grid[1])
        labels = [f"Seed {r['seed']}" for r in rows]
        low, high = (np.array([r[field][f] for r in rows]) for f in ("response_low", "response_high"))
        ps.interval_plot(response, labels, (low + high) / 2, low, high, reference=0.)
        for key, marker, label in (("released_correction", "x", "Released"), ("complete_response", "+", "Full")):
            response.plot([r[field][key] for r in rows], range(len(rows)), marker, label=label,
                          color="C3" if label == "Full" else "C2")
        response.legend()
        response.set_xlabel("Correction and response range (pp)")
    elif kind in ("window", "window-forecast", "witness"):
        rows = [r for r in data if r["encoder"] == item["key"]]
        if kind == "witness":
            _panel(ax, _triplet(_paths(rows, lambda r: r["witness"]["forecasts"])), ps)
        elif kind == "window":
            paths = _paths(rows, lambda r: {arm: v["displacement"] for arm, v in r["variants"].items()})
            _panel(ax, _triplet(paths, displacement=True), ps, displacement=True)
        else:
            paths = _paths(rows, lambda r: {**r["controls"], **{k: v["triplet"] for k, v in r["variants"].items()}})
            _panel(ax, _triplet(paths), ps, row=rows[0])
    elif kind == "loss":
        _loss(ax, data, ps)
    elif kind == "origin":
        row = data[item["key"]]
        paths, changes = _national(row)
        _panel(ax, _triplet(paths), ps, row=row, labels=item["labels"], changes=changes)
    else:   # pragma: no cover - plan() only emits the kinds above
        raise ValueError(f"unknown figure kind {kind!r}")


def draw(results, out=None, *, body_pt=10):
    """Draw every planned figure; returns the written PDF paths."""
    try:
        import matplotlib
    except ModuleNotFoundError as error:
        raise RuntimeError("matplotlib is not installed in this interpreter; install the repository's "
                           "`figures` extra to draw the illustrative figures") from error
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from Unemployment_Forecast_Benchmark import ps_figures as ps

    results = Path(results)
    out = Path(out or results / "figures")
    written = []
    for item in plan(results):
        ps.apply_style(body_pt=body_pt, printed_width_fraction=WIDTH)
        multi = (item["kind"] in ("pair", "retraction", "window", "witness", "origin")
                 or item["kind"].endswith("-forecast"))
        fig, ax = plt.subplots(layout="constrained" if multi else None)
        _draw(ax, item, results, ps)
        written.append(ps.save_figure(fig, out / f"{item['figure']}.pdf"))
        plt.close(fig)
    return written
