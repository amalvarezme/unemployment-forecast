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
                if kind == "pair" and any(r["first_reversal_or_erasure"] for r in mine):
                    add(f"e7-retraction-{encoder}", source, "retraction", encoder)
                if any(r.get("witness") for r in mine):
                    add(f"{name}-witness-{encoder}", source, "witness", encoder)
    for e in ("e7", "e8", "e9"):
        add(f"{e}-loss-terms", f"{e}/history-{e}.json", "loss")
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
    elif kind in ("pair", "retraction"):
        field = "earliest_pair" if kind == "pair" else "first_reversal_or_erasure"
        rows = [r for r in data if r["encoder"] == item["key"] and r[field]]
        labels = [f"Seed {r['seed']}" for r in rows]
        low, high = (np.array([r[field][f] for r in rows]) for f in ("response_low", "response_high"))
        ps.interval_plot(ax, labels, (low + high) / 2, low, high, reference=0.)
        for key, marker, label in (("released_correction", "x", "Released"), ("complete_response", "+", "Full")):
            ax.plot([r[field][key] for r in rows], range(len(rows)), marker, label=label)
        ax.legend()
        ax.set_xlabel("Correction and response range (pp)")
    elif kind in ("window", "witness"):
        rows = [r for r in data if r["encoder"] == item["key"]]
        values = [r["witness"]["forecasts"] if kind == "witness" else
                  {arm: v["displacement"] for arm, v in r["variants"].items()} for r in rows]
        arms = [arm for arm in values[0] if all(arm in v for v in values)]
        # Every dot is a fitted seed, not a confidence interval.
        for i, row in enumerate(rows):
            for j, name in enumerate(("P", "E", "U")):
                x = np.arange(len(arms)) + (j - 1) * .2
                ax.plot(x, [values[i][arm][j] for arm in arms], ("o", "x", "+")[j],
                        color=f"C{j}", label=name if i == 0 else None)
        ax.set_xticks(range(len(arms)), arms, rotation=45, ha="right")
        ax.legend()
        ax.set_ylabel("Forecast (%)" if kind == "witness" else "Displacement from free (pp)")
    elif kind == "loss":
        _loss(ax, data, ps)
    elif kind == "origin":
        row = data[item["key"]]
        history = [h["rates"][2] for h in row["history"]]
        ps.forecast_plot(ax, list(range(-len(history), 0)), history, [0], [row["reference"][2]],
                         {name: [values[2]] for name, values in row["forecasts"].items()})
        ax.set_xlabel("\n".join([f"Months from {row['month']}", *item["labels"]]))
        ax.set_ylabel("Unemployment rate (%)")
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
        fig, ax = plt.subplots()
        _draw(ax, item, results, ps)
        written.append(ps.save_figure(fig, out / f"{item['figure']}.pdf"))
        plt.close(fig)
    return written
