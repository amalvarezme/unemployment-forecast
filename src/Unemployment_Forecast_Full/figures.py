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
            add(f"e6-disclosure-{fit['encoder']}-{fit['seed']}", "e6/illustrative/disclosures.json", "disclosure",
                [fit["encoder"], fit["seed"]])
        add("e6-interior-extremum", "e6/illustrative/disclosures.json", "interior")
    for name, source, kind in (("e7-pair", "e7/illustrative/pairs.json", "pair"),
                               ("e8-window", "e8/illustrative/window.json", "window")):
        if (results / source).is_file():
            for encoder in sorted({r["encoder"] for r in _read(results / source)}):
                add(f"{name}-{encoder}", source, kind, encoder)
    for e in ("e7", "e8", "e9"):
        add(f"{e}-loss-terms", f"{e}/history-{e}.json", "loss")
    if (results / "e9/illustrative/origins.json").is_file():
        data = _read(results / "e9/illustrative/origins.json")
        for key, label in (("first_origin", "first"), ("first_post_break_origin", "post-break")):
            if data.get(key):
                add(f"e9-origin-{label}", "e9/illustrative/origins.json", "origin", key)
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
        ax.set_xlabel("Fixed total (thousands)")
        ax.set_ylabel("Net circulation (pp)")
    elif kind == "disclosure":
        fit = next(f for f in data["fits"] if [f["encoder"], f["seed"]] == item["key"])
        case = fit["cases"][0]
        ps.line_plot(ax, case["curve"]["k"], {"Response d(k)": case["curve"]["response"]})
        ax.axvspan(*case["masked"]["cycle"], alpha=.15)
        ax.set_xlabel("Cycle k (pp)")
        ax.set_ylabel("Response (pp)")
    elif kind == "interior":
        ps.line_plot(ax, data["interior_extremum"]["k"], {"Response d(k)": data["interior_extremum"]["response"]})
        ax.set_xlabel("Cycle k")
        ax.set_ylabel("Response")
    elif kind == "pair":
        rows = [r for r in data if r["encoder"] == item["key"] and r["earliest_pair"]]
        labels = [f"seed {r['seed']}" for r in rows]
        pick = lambda f: [r["earliest_pair"][f] for r in rows]
        ps.interval_plot(ax, labels, pick("released_correction"), pick("response_low"), pick("response_high"),
                         reference=0.0)
        ax.set_xlabel("Correction and response range (pp)")
    elif kind == "window":
        row = next(r for r in data if r["encoder"] == item["key"])
        ps.grouped_bars(ax, ["P", "E", "U"], {arm: v["displacement"] for arm, v in row["variants"].items()
                                              if arm != "Free"})
        ax.set_ylabel("Displacement from the free triplet (pp)")
    elif kind == "loss":
        _loss(ax, data, ps)
    elif kind == "origin":
        row = data[item["key"]]
        history = [h["rates"][2] for h in row["history"]]
        ps.forecast_plot(ax, list(range(-len(history), 0)), history, [0], [row["reference"][2]],
                         {name: [values[2]] for name, values in row["forecasts"].items()})
        ax.set_xlabel(f"Months from the origin {row['month']}")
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
