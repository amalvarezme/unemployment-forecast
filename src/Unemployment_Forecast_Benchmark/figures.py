"""Render v01 PDFs from saved observations only. Never call a model or fit."""

from collections import defaultdict
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from . import ps_figures as ps


def _load(path):
    return json.loads(path.read_text())


def _figure(n=1):
    ps.apply_style(body_pt=10, aspect=.58 if n == 1 else .39*n)
    fig, axes = plt.subplots(n, 1, squeeze=False, layout="constrained")
    return fig, axes[:, 0]


def _save(fig, out, key):
    try:
        ps.save_figure(fig, out/f"{key}.pdf")
    finally:
        plt.close(fig)


def _series(ax, times, curves, ylabel):
    means, bands = {}, {}
    for key, values in curves.items():
        matrix = np.asarray(values)
        mean = matrix.mean(0)
        means[key] = mean
        bands[key] = (matrix.min(0), matrix.max(0))
    ps.line_plot(ax, times, means, bands=bands)
    ax.set_ylabel(ylabel)


def _e1(root, out):
    history = _load(root/"history.json")
    for model in sorted({r["model"] for r in history}):
        rows = [r for r in history if r["model"] == model]
        steps = [r["step"] for r in rows]
        fig, axes = _figure(3)
        for ax, key, label in zip(axes, ("loss_data", "log_scale", "loss"), ("Data fit", "Log scale", "Total")):
            means = np.array([r[key] for r in rows])
            sd = np.array([r[key+"_sd"] for r in rows])
            ps.line_plot(ax, steps, {model: means}, bands={model: (means-sd, means+sd)})
            ax.set_ylabel(label)
        axes[-1].set_xlabel("Adam update · pooled fit mean ± SD")
        _save(fig, out, "e1-loss-"+model)
    for idx, example in enumerate(_load(root/"illustrative/forecasts.json")):
        tag = f"{idx:03}-{example['track']}-{example['iso']}-{example['variant']}-{example['origin']}"
        y, cpi, fx = np.asarray(example["prefix"]).T
        times = np.arange(1-len(y), 1)
        models = defaultdict(list)
        for row in example["forecasts"]:
            models[row["arm"]].append(row)
        if not models:
            continue
        predictions, bands = {}, {}
        for arm, rows in models.items():
            rows.sort(key=lambda r: r["lead"])
            predictions[arm] = [r["forecast"] for r in rows]
            if "member_min" in rows[0]:
                bands[arm] = tuple([r[key] for r in rows] for key in ("member_min", "member_max"))
        lag = int(example["variant"][-1]) if example["variant"] in ("lag1", "lag2") else 0
        fig, axes = _figure(3)
        ps.forecast_plot(axes[0], times, y, [r["lead"]+lag for r in rows],
                         [r["target"] for r in rows], predictions, bands=bands)
        axes[0].legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.45))
        axes[0].set_ylabel("Unemployment (%)")
        for ax, values, label in zip(axes[1:], (cpi, fx), ("CPI change (%)", "Local / USD")):
            ps.line_plot(ax, times, {label: values})
            ax.set_ylabel(label)
        axes[-1].set_xlabel("Periods from cutoff · shading: member range, not a CI")
        _save(fig, out, "e1-forecast-"+tag)
        traces = [r["trace"] for r in example["ph_traces"] if r["trace"]]
        if traces:
            fig, axes = _figure(3)
            for ax, keys, label in zip(axes, (["energy"], ["forcing", "dissipation"], ["balance"]),
                                       ("Latent energy", "Flow", "Balance error")):
                curves = {k: [[r[k] for r in trace] for trace in traces] for k in keys}
                _series(ax, [r["step"] for r in traces[0]], curves, label)
            axes[-1].set_xlabel("Native forecast step · shading: member range")
            _save(fig, out, "e1-energy-"+tag)


def _e2(root, out):
    losses = defaultdict(list)
    for row in _load(root/"tables/losses.json"):
        losses[row["arm"], row["block"]].append(row)
    for (arm, block), rows in losses.items():
        fig, (ax,) = _figure()
        means = np.array([r["mean"] for r in rows])
        sd = np.array([r["sd"] for r in rows])
        ps.line_plot(ax, [r["step"] for r in rows], {arm: means}, bands={arm: (means-sd, means+sd)})
        ax.set_xlabel("Adam update")
        ax.set_ylabel("Scalar MSE · fit mean ± SD")
        _save(fig, out, f"e2-loss-{arm}-{block:02}")
    for file in sorted((root/"illustrative").glob("*.json")):
        saved = _load(file)
        example = saved["example"]
        h, ports = example["horizons"], example["ports"]
        y = np.asarray(example["forecasts"])
        fig, (forecast, inputs) = _figure(2)
        ps.forecast_plot(forecast, range(-5, 1), example["history"][:6], h, example["truth"],
                         {"Student mean": y.mean(0)}, bands={"Student mean": (y.min(0), y.max(0))})
        forecast.set_ylabel("Scalar observation")
        forecast.set_xlabel("Month · shading: member range, not a CI")
        past = np.asarray(example["history"][6:]).reshape(6, 4)
        drivers = np.vstack([past, example["future"], example["future"]])
        ps.line_plot(inputs, [*range(-5, 1), 1, 12], dict(zip(ports, drivers.T)))
        inputs.set_xlabel("Month")
        inputs.set_ylabel("Physical input")
        inputs.legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.25))
        _save(fig, out, "e2-forecast-"+file.stem)
        for coalition in ("full", "empty"):
            paths = [m[coalition] for m in example["paths"]]
            times = [r["time"] for r in paths[0]]
            fig, axes = _figure(3)
            for ax, keys, label in zip(axes, (("interaction", "resistance", "forcing"),
                    ("projected", "chain"), ("state_residual", "energy_residual")),
                    ("Signed increment", "Readout residual", "Numerical residual")):
                curves = {k: [[step[k] for step in path] for path in paths] for k in keys}
                _series(ax, times, curves, label)
                ax.legend(ncol=len(keys), loc="upper center", bbox_to_anchor=(.5, 1.25))
            axes[-1].set_xlabel(f"Month · {coalition} coalition · shading: member range")
            _save(fig, out, f"e2-path-{file.stem}-{coalition}")
        fig, axes = _figure(2)
        labels = [f"{port[-1] if port!='null' else 'N'}:{lead}" for port in ports for lead in h]
        x = np.arange(len(labels))
        for offset, key, label in ((-.1, "intervals", "Oracle"), (.1, "learned_hull", "Fitted")):
            lo, hi = np.asarray(example[key]).reshape(-1, 2).T
            axes[0].vlines(x+offset, lo, hi, label=label, color="C0" if offset < 0 else "C1")
        axes[0].axhline(0, color="0.5", linestyle=":")
        axes[0].legend()
        axes[0].set_ylabel("Interaction range")
        _decisions(axes[1], {"Consensus": example["unanimous"], "Magnitude": example["magnitude"]})
        for ax in axes:
            ax.set_xticks(x, labels)
        axes[1].set_xlabel("Physical port : month (N = null)")
        _save(fig, out, "e2-signs-"+file.stem)
        fig, axes = _figure(2)
        for ax, key, label in zip(axes, ("first_eligible", "first_withheld"), ("First eligible", "First withheld")):
            case = saved[key]
            ax.set_ylabel(label)
            if case is None:
                ax.text(.5, .5, "No such case", ha="center", va="center", transform=ax.transAxes)
                continue
            estimates = case["estimates"]
            ax.plot(range(1, len(estimates)+1), estimates, "o", label="Fitted internal sum")
            ax.axhline(case["truth"], color="C1", linestyle="--", label="Reference")
            ax.axhline(0., color="0.55", linestyle=":")
            ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.3))
            ax.set_xlabel(f"Member rank · {case['port']}, month {case['horizon']} · "
                          f"consensus {case['sign']:+d}, magnitude {case['magnitude']:+d}")
        _save(fig, out, "e2-cases-"+file.stem)


def _decisions(ax, decisions):
    for offset, (policy, values) in enumerate(decisions.items()):
        y = np.asarray(values).ravel()
        ax.plot(np.arange(len(y)) + .13*(offset-(len(decisions)-1)/2), y, "o", ms=3, label=policy)
    ax.set_yticks([-1, 0, 1], ["−", "0", "+"])
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.4))
    ax.set_ylabel("Sign")


def _e3(root, out):
    groups = defaultdict(list)
    for row in _load(root/"tables/illustrations.json"):
        groups[row["block"]].append(row)
    for block, rows in groups.items():
        fig, (ax,) = _figure()
        _decisions(ax, {"Reference": rows[0]["reference"], **{r["policy"]: r["signs"] for r in rows}})
        ax.set_xticks(range(12), [f"{p}:{h}" for p in ("1", "2", "3", "N") for h in (1, 6, 12)])
        ax.set_xlabel("Physical port : month · 0 = immaterial reference or abstention")
        _save(fig, out, f"e3-decisions-{block:02}")
    blocks = _load(root/"tables/blocks.json")
    for null in (False, True):
        fig, panel = _figure(2 if null else 1)
        ax = panel[0]
        for policy in ("unanimous", "pooled", "separate"):
            points = [r["rule"] for r in blocks if r["policy"] == policy and "_h" in r["group"]
                      and r["group"].startswith("null_") == null]
            issued = [r for r in points if r["issued"]]
            silent = sum(r["silent"] for r in points)
            ax.plot([r["coverage"] for r in issued], [r["risk"] for r in issued],
                    "o", ms=3, alpha=.65, label=f"{policy}: {silent} silent")
        ax.axhline(.1, color="0.5", linestyle=":")
        ax.set_xlim(-.02, 1.02)
        ax.set_ylim(-.02, 1.02)
        ax.set_xlabel("Coverage per block and horizon · silent groups have no risk")
        ax.set_ylabel("Null leakage risk" if null else "Unsupported share")
        ax.legend()
        if null:
            leads = [1, 6, 12]
            for i, policy in enumerate(("unanimous", "pooled", "separate")):
                rows = [r for r in blocks if r["policy"] == policy and r["group"].startswith("null_h")]
                offsets = [leads.index(int(r["group"].split("_h")[1])) + .13*(i-1) for r in rows]
                panel[1].plot(offsets, [r["rule"]["issued"] for r in rows], "o", ms=3, label=policy)
            panel[1].set_xticks(range(3), leads)
            panel[1].set_ylabel("Null reports per block")
            panel[1].set_xlabel("Month")
            panel[1].legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.3))
        _save(fig, out, "e3-null" if null else "e3-risk")
    metrics = {r["group"]: r["rule"] for r in _load(root/"tables/metrics.json") if r["policy"] == "separate"}
    fig, axes = _figure(3)
    for ax, label in zip(axes, ("coverage", "recovery", "risk")):
        matrix = [[metrics[f"port{i}_h{h}"][label]["estimate"] for h in (1, 6, 12)] for i in (1, 2, 3)]
        ps.heatmap_plot(ax, np.asarray(matrix, dtype=float), x_labels=[1, 6, 12],
                        y_labels=["Port 1", "Port 2", "Port 3"], colorbar=False)
        ax.images[0].set_clim(0., 1.)
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                ax.text(j, i, "NA" if value is None else f"{value:.1%}", ha="center", va="center",
                        color="white" if value is not None and value < .5 else "black")
        ax.set_ylabel(label.capitalize())
    axes[-1].set_xlabel("Month · NA = incomplete support")
    _save(fig, out, "e3-heatmap")


def render(root, destination):
    """Read saved stage outputs and write vector figures; never mutate source records."""
    root, out = Path(root), Path(destination)
    out.mkdir(parents=True, exist_ok=True)
    for stage, plot in (("e1", _e1), ("e2", _e2), ("e3", _e3)):
        if (root/stage).is_dir():
            plot(root/stage, out)
