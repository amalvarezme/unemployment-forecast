"""Manuscript figures of the held-out Results, drawn at the printed size of the paper.

Reads only the recorded Results (illustrative/*.json, summary.json, significance*.json, timing.json) and, for the
phase portraits, the planes of the E13 reading through the product's own `child_lenses`. Writes vector PDFs with
embedded text to Results/figures/paper/ through the kit helper `ps_figures` (apply_style / save_figure).

Run from the repository root with the target interpreter:
    PYTHONPATH=src .venv/bin/python Unemployment-Forecast-Heldout/paper_figures.py [figure-id ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from Unemployment_Forecast.channel_shares import channel_order
from Unemployment_Forecast_Benchmark.ps_figures import (apply_style, forecast_plot, heatmap_plot, loss_terms_plot,
                                                        save_figure)

RESULTS = HERE / "Results"
ILL = RESULTS / "illustrative"
OUT = RESULTS / "figures" / "paper"
BODY_PT = 11
TEXT_WIDTH_PT = 455.24409            # \textwidth of paper/main.tex (a4paper, margin=2.5cm)
GROUP_LABEL = {"Europe": "Europe", "Balkans": "Balkans", "Pacific Alliance": "Pacific\nAlliance",
               "Other Latin America": "Other Latin\nAmerica"}


import Unemployment_Forecast_Benchmark.ps_figures as psf
from matplotlib.ticker import FuncFormatter

psf.PAD_INCHES = 0.0                 # the tight crop alone; `place` refuses a margin wider than 4 pt
SCALE = {"draw": 1.0}                # drawing width / declared width, tuned per figure so the crop prints at scale 1
DECLARED = {}
PDF_TEXT_WIDTH_PT = TEXT_WIDTH_PT * 72 / 72.27


def style(fraction: float, aspect: float):
    DECLARED["fraction"] = fraction
    return apply_style(BODY_PT, fraction, text_width_pt=TEXT_WIDTH_PT * SCALE["draw"], aspect=aspect)


def plain_log(axis):
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(FuncFormatter(lambda v, _: ""))


def js(path):
    return json.loads(Path(path).read_text())


def tag(ax, letter, x=0.03, y=0.95):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="left", va="top")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    save_figure(fig, OUT / f"{name}.pdf", png_preview=True)
    plt.close(fig)
    img = matplotlib.image.imread(OUT / f"{name}.png")
    width_pt = img.shape[1] / 200 * 72
    SCALE["width_pt"] = width_pt
    SCALE["target_pt"] = DECLARED["fraction"] * PDF_TEXT_WIDTH_PT
    print("wrote", name, f"{width_pt / SCALE['target_pt']:.3f} of the declared width")


def palette():
    return matplotlib.rcParams["axes.prop_cycle"].by_key()["color"]


def fig_loss():
    d = js(ILL / "e10-loss-terms.json")
    terms = {k.replace("_", " "): d["mean_over_seeds"][k] for k in ("squared_error", "seasonal_deviation", "group_pattern", "total")}
    w, h = style(0.62, 0.66)
    fig, ax = plt.subplots(figsize=(w, h))
    loss_terms_plot(ax, d["epochs"], terms)
    ax.set_xlabel("Epoch")
    plain_log(ax.yaxis)
    ax.set_ylabel("Loss term (mean of three seeds)")
    ax.legend(loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    save(fig, "rd-loss-terms")


def fig_decomposition():
    d = js(ILL / "e10-decomposition.json")
    w, h = style(1.0, 0.42)
    fig, axes = plt.subplots(1, 4, figsize=(w, h), sharey=True)
    for i, (ax, (g, c)) in enumerate(zip(axes, d["examples"].items())):
        parts = d["mean_components_by_horizon"][g]
        pos, neg = np.zeros(4), np.zeros(4)
        for name, key in (("highway", "skip"), ("core", "deep"), ("seasonal", "seasonal")):
            v = np.array(parts[key])
            ax.bar(range(4), v, bottom=np.where(v >= 0, pos, neg), label=name, width=.7)
            pos, neg = pos + np.clip(v, 0, None), neg + np.clip(v, None, 0)
        ax.axhline(0, color="0.5", linewidth=.6)
        ax.set_xticks(range(4), ["h1", "h2", "h3", "h4"])
        ax.set_xlabel(f"({'abcd'[i]}) {c}\n{GROUP_LABEL[g]}")
    axes[0].set_ylabel("Mean component (scaled units)")
    axes[0].set_ylim(-0.95, 0.30)
    axes[1].legend(loc="lower left", frameon=False)
    save(fig, "rd-decomposition")


def adopted():
    """The readings of the adopted PSANH (E31)."""
    return js(RESULTS / "e31" / "summary.json")


def fig_examples():
    d = adopted()["examples"]
    z = np.load(RESULTS / "e30" / "folds" / "2023.npz")          # the LSTNet with the inner choice of every forecaster
    at = {(str(c), int(o)): i for i, (c, o) in enumerate(zip(z["country"], z["origin"]))}
    for c, e in d.items():
        e["predictions"]["Pooled LSTNet"] = np.mean([z[f"LSTNet|{s}"][at[c, int(e["origin"])]] for s in (801, 802, 803)], 0).tolist()
    w, h = style(1.0, 0.72)
    fig, axes = plt.subplots(2, 2, figsize=(w, h))
    for i, (ax, (c, e)) in enumerate(zip(axes.ravel(), d.items())):
        centre, half, band = (np.array(x) for x in (e["predictions"]["PSANH"], e["interval"], e["band"]))
        forecast_plot(ax, e["t_input"], e["y_input"], e["t_output"], e["target"], e["predictions"])
        for line in ax.get_lines():
            if line.get_label() == "PSANH":
                line.set_zorder(5)
                line.set_linewidth(line.get_linewidth() * 2)
        ax.fill_between(e["t_output"], centre - band, centre + band, color="0.8", alpha=.6, linewidth=0, zorder=0,
                        label="90% band for the whole path")
        ax.errorbar(e["t_output"], centre, yerr=half, fmt="none", ecolor="0.35", elinewidth=1., capsize=2.5, zorder=4,
                    label="90% interval by horizon")
        ax.set_xlabel(f"({'abcd'[i]}) {c} ({e['group']})")
        ax.set_xticks([2021, 2022, 2023])
        if i % 2 == 0:
            ax.set_ylabel("Unemployment rate (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    limits = [ax.get_ylim() for ax in axes.ravel()]
    span = float(np.ceil(max(hi - lo for lo, hi in limits)))     # one vertical span for the four panels
    for ax, (lo, hi) in zip(axes.ravel(), limits):
        if ax.get_legend():
            ax.get_legend().remove()
        low = max((lo + hi) / 2 - span / 2, 0.)
        ax.set_ylim(low, low + span)
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0), borderpad=0.1)
    fig.tight_layout()
    save(fig, "rd-examples")


def fig_profiles():
    """Seed-mean seasonal levels of the adopted network, economies across and quarters down, one scale."""
    folds = {y: js(RESULTS / "e31" / "levels" / f"{y}.json")["levels"] for y in (2023, 2025)}
    names = sorted(folds[2023]["801"])
    data = {y: np.mean([[v[c] for c in names] for v in f.values()], 0).T for y, f in folds.items()}
    top = max(np.abs(v).max() for v in data.values())
    w, h = style(1.0, 0.36)
    fig, axes = plt.subplots(2, 1, figsize=(w, h), sharex=True)
    for i, (ax, (y, v)) in enumerate(zip(axes, data.items())):
        heatmap_plot(ax, v, x_labels=names if i else None, y_labels=["Q1", "Q2", "Q3", "Q4"], colorbar=False)
        ax.images[0].set_clim(-top, top)
        ax.set_ylabel(f"({'ab'[i]}) {y}")
    axes[1].tick_params(axis="x", rotation=90)
    fig.colorbar(axes[1].images[0], ax=list(axes), pad=0.02, fraction=0.04, label="Level (pp)")
    save(fig, "rd-profiles")


def fig_forest():
    s = js(RESULTS / "e32" / "summary.json")["accuracy"]
    rename = {"Ridge": "Pooled ridge", "LSTNet": "Pooled LSTNet"}
    order = ["SARIMA", "Gradient boosting", "Local linear", "LSTNet", "Ridge", "Persistence", "Seasonal naive"]
    controls = ["Gradient boosting and SARIMA", "LSTNet and SARIMA", "Ridge and SARIMA", "network alone", "network with the highway"]
    w, h = style(1.0, 0.62)
    fig, axes = plt.subplots(1, 2, figsize=(w, h), sharey=True)
    c = palette()
    for i, (ax, view, title) in enumerate(zip(axes, ("h1", "path"), ("One quarter", "Whole path"))):
        tests = {t["forecaster"]: t for t in s[view]["tests"]}
        rows = [tests[k] for k in order] + [s[view]["controls"][k] for k in controls]
        for r, t in enumerate(rows):
            ax.plot(t["quarter"], [r - .17] * 2, color=c[0], lw=1.4)
            ax.plot(t["economy"], [r + .17] * 2, color=c[1], lw=1.4)
            ax.plot([t["mean"]], [r - .17], "o", color=c[0], ms=4)
            ax.plot([t["mean"]], [r + .17], "s", color=c[1], markerfacecolor="white", ms=4)
        ax.axvline(0, color="0.4", ls="--", lw=.8)
        ax.axhline(len(order) - .5, color="0.7", lw=.6)
        ax.set_xlabel(f"({'ab'[i]}) {title} (pp)")
    axes[0].set_yticks(range(len(rows)), [rename.get(k, k) for k in order] + ["Boosting and SARIMA", "LSTNet and SARIMA", "Ridge and SARIMA",
                                                                             "PSANH's network alone", "Network with highway"])
    axes[0].set_ylim(len(rows) - .5, -.6)
    axes[0].plot([], [], "o-", color=c[0], label="Quarter bootstrap")
    axes[0].plot([], [], "s-", color=c[1], markerfacecolor="white", label="Economy bootstrap")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout()
    save(fig, "rd-contrasts")


def fig_ablation():
    nc = {r["comparison"]: r for r in js(RESULTS / "significance_no_claim.json")}
    s12 = js(RESULTS / "summary.json")["e12"]["contrast"]
    arms = [("Attention encoder, ridge skip", "attention-ridge"), ("LSTNet core, ridge skip", "lstnet-core-ridge"),
            ("Attention encoder, highway", "attention-highway"), ("LSTNet core, highway", "lstnet-core-highway")]
    w, h = style(1.0, 0.62)
    fig, ax = plt.subplots(figsize=(w, h))
    c = palette()
    off = [-.27, -.09, .09, .27]
    for i, (lab, key) in enumerate(arms):
        for k in range(4):
            r = nc[f"E10-factorial-{key}-h{k+1}-quarter"]
            ax.plot([r["ci_low"], r["ci_high"]], [i + off[k]] * 2, color=c[k], lw=1.4)
            ax.plot([r["effect_size"]], [i + off[k]], "o", color=c[k], ms=4)
    lo, hi = s12["quarter_two_sided"]
    ax.plot([lo, hi], [4 + off[0]] * 2, color=c[0], lw=1.4)
    ax.plot([s12["mean"]], [4 + off[0]], "o", color=c[0], ms=4)
    ax.axvline(0, color="0.4", ls="--", lw=.8)
    ax.axhline(3.5, color="0.7", lw=.6)
    ax.set_yticks(range(5), [a[0] for a in arms] + ["Zero start of the seasonal term\n(five economies, h1)"])
    ax.set_ylim(4.6, -.6)
    ax.set_xlabel("PSANH minus variant, mean absolute error (pp)")
    for k in range(4):
        ax.plot([], [], "o-", color=c[k], label=f"h{k+1}")
    ax.legend(loc="lower left", ncol=4, frameon=False, bbox_to_anchor=(0.0, 1.0))
    save(fig, "rd-ablation")


def fig_coverage():
    s = js(RESULTS / "summary.json")["e11"]
    groups = list(s)
    w, h = style(0.8, 0.62)
    fig, ax = plt.subplots(figsize=(w, h))
    c = palette()
    ax.axhspan(.85, .95, color="0.85", lw=0)
    ax.axhline(.90, color="0.4", ls="--", lw=.8)
    for k in range(4):
        ax.plot(np.arange(4) + (k - 1.5) * .12, [s[g]["by_h"][k] for g in groups], "o", color=c[k], ms=4, label=f"h{k+1}")
    ax.plot(range(4), [s[g]["coverage"] for g in groups], "D", color="black", ms=5, label="all horizons")
    ax.set_xticks(range(4), [GROUP_LABEL[g] for g in groups])
    ax.set_ylabel("Coverage of the 90% interval")
    ax.set_ylim(.84, 1.01)
    ax.legend(loc="lower right", ncol=2, frameon=False)
    save(fig, "rd-coverage")


def fig_planes():
    from Unemployment_Forecast.heldout import child_lenses
    lens = child_lenses()
    lab = {"LTU plane (u, long-term share)": ("Unemployment rate (std.)", "Long-term share (std.)"),
           "Beveridge (u, vacancies)": ("Unemployment rate (std.)", "Vacancies (std.)"),
           "Goodwin (employment rate, wage share)": ("Employment rate, 100 minus u (std.)", "Wage share (std.)"),
           "Informality (u, informal employment share)": ("Unemployment rate (std.)", "Informal share (std.)")}
    w, h = style(1.0, 1.08)
    fig, axes = plt.subplots(2, 2, figsize=(w, h))
    for i, (ax, (name, p)) in enumerate(zip(axes.ravel(), lens["planes"].items())):
        Z, A, own = np.array(p["Z"]), np.array(p["A"]), np.array(p["own"])
        g = np.linspace(-2.5, 2.5, 9)
        X, Y = np.meshgrid(g, g)
        ax.quiver(X, Y, A[0, 0] * X + A[0, 1] * Y, A[1, 0] * X + A[1, 1] * Y, color="0.55", angles="xy")
        for ci in sorted(set(own))[:8]:
            ax.plot(Z[own == ci, 0], Z[own == ci, 1], linewidth=0.6, label=str(ci))
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=8,
                  handlelength=1.2, columnspacing=0.8, borderaxespad=0.2)
        ax.set_xlabel(f"({'abcd'[i]}) " + lab[name][0])
        ax.set_ylabel(lab[name][1])
    fig.tight_layout()
    save(fig, "rd-planes")


CHANNEL_LABEL = {"own unemployment history": "Own: unemployment history",
                 "youth and prime-age unemployment": "Age: youth and prime-age",
                 "participation and employment": "Age: participation, employment",
                 "education composition": "Skills: education shares",
                 "unemployment by education": "Skills: unemployment",
                 "long-term unemployment share": "Persistence: long-term",
                 "labour-market flows": "Worker flows",
                 "regime flags (break, COVID)": "Regime flags",
                 "country identity": "Country level, season"}


E17_GROUP = {"Own unemployment history": "own unemployment history",
             "Youth and prime-age unemployment": "youth and prime-age unemployment",
             "Participation and employment": "participation and employment",
             "Long-term share": "long-term unemployment share", "Education composition": "education composition",
             "Unemployment by education": "unemployment by education", "Flows": "labour-market flows",
             "Break and pandemic flags": "regime flags (break, COVID)", "Country identity": "country identity"}


def channel_rows(names):
    """Row order and labels of the share heatmaps, input groups read by economic channel."""
    order = channel_order(names)
    return order, [CHANNEL_LABEL[names[i]] for i in order]


def channel_rules(ax, names):
    """White rules between channels."""
    ordered = [names[i] for i in channel_order(names)]
    prefix = [CHANNEL_LABEL[n].split(":")[0] for n in ordered]
    for r in range(1, len(ordered)):
        if prefix[r] != prefix[r - 1]:
            ax.axhline(r - 0.5, color="white", linewidth=1.6)


JOINED = [("the two rate groups together", "Unemployment, participation,\nemployment rates"), ("country identity", "Country level, season"),
          ("unemployment by education", "Unemployment by education"), ("education composition", "Education shares"),
          ("youth and prime-age unemployment", "Youth and prime-age"), ("long-term unemployment share", "Long-term share"),
          ("labour-market flows", "Worker flows"), ("regime flags (break, COVID)", "Regime flags")]


def fig_shares():
    d = js(RESULTS / "e31" / "halves.json")
    order = [d["joined_names"].index(k) for k, _ in JOINED]
    w, h = style(1.0, 0.52)
    fig, axes = plt.subplots(1, 4, figsize=(w, h), sharey=True)
    top = max(v for g in GROUP_LABEL for row in d["joined_shares"][g] for v in row)
    for i, (ax, g) in enumerate(zip(axes, GROUP_LABEL)):
        rows = [d["joined_shares"][g][k] for k in order]
        heatmap_plot(ax, rows, x_labels=["h1", "h2", "h3", "h4"], y_labels=[n for _, n in JOINED] if i == 0 else None, colorbar=False)
        ax.images[0].set_cmap("Blues")
        ax.images[0].set_clim(0, top)
        ax.set_xlabel(f"({'abcd'[i]}) " + GROUP_LABEL[g])
        for r, row in enumerate(rows):
            for q, v in enumerate(row):
                ax.text(q, r, f"{v:.0f}", ha="center", va="center", color=shade(ax.images[0], v))
    fig.colorbar(axes[-1].images[0], ax=list(axes), pad=0.02, fraction=0.05, label="Share of absolute attribution (%)")
    save(fig, "rd-shares")


def shade(image, value):
    """Text ink over a cell: white on the dark end of the ramp, black elsewhere."""
    r, g, b, _ = image.cmap(image.norm(value))
    return "white" if .299 * r + .587 * g + .114 * b < .5 else "black"


ECONOMY_COLUMNS = [("the two rate groups together", "Main rates"), ("country identity", "Level, season"), ("unemployment by education", "Unemp. by educ."),
                   ("education composition", "Education shares"), ("youth and prime-age unemployment", "Youth, prime-age"),
                   ("long-term unemployment share", "Long-term share"), ("labour-market flows", "Worker flows"), ("regime flags (break, COVID)", "Regime flags")]
RATIO_COLUMNS = [("Network of PSANH", "PSANH net."), ("Ridge", "Ridge"), ("Gradient boosting", "Boosting"), ("LSTNet", "LSTNet")]


def fig_economies():
    """Rows are economies in the order of their groups; (a) shares over the path, (b) first-group deletion ratios."""
    d = js(RESULTS / "e32" / "by_economy.json")
    alone = js(RESULTS / "e32" / "closing.json")["ratios"]
    rows = [(g, c) for g in GROUP_LABEL for c in sorted(d["group"]) if d["group"][c] == g]
    pick = [d["names"].index(k) for k, _ in ECONOMY_COLUMNS]
    shares = np.array([[d["shares"]["path"][c][j] for j in pick] for _, c in rows])
    ratios = np.array([[alone[v]["economies"][m][c] for v in ("h1", "path") for m, _ in RATIO_COLUMNS] for _, c in rows])
    w, h = style(1.0, 1.13)
    fig, axes = plt.subplots(1, 2, figsize=(w, h), sharey=True)
    short = [n for _, n in RATIO_COLUMNS]
    for ax, data, names, cmap, form, title in ((axes[0], shares, [n for _, n in ECONOMY_COLUMNS], "Blues", "{:.0f}", "(a) Share of attribution over the path (%)"),
                                               (axes[1], ratios, short * 2, "Oranges", "{:.1f}", "(b) Deletion ratio of the first group")):
        heatmap_plot(ax, data, x_labels=names, y_labels=[c for _, c in rows], colorbar=False)
        image = ax.images[0]
        image.set_cmap(cmap)
        image.set_clim(0, data.max())
        ax.tick_params(axis="x", rotation=90, length=0)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(title)
        ax.xaxis.set_label_coords(.5, -.21)
        for r, row in enumerate(data):
            for q, v in enumerate(row):
                ax.text(q, r, form.format(v), ha="center", va="center", color=shade(image, v))
        for r in range(1, len(rows)):
            if rows[r][0] != rows[r - 1][0]:
                ax.axhline(r - .5, color="black", linewidth=1.4)
    ax = axes[1]
    ax.axvline(3.5, color="black", linewidth=1.4)
    for x, name in ((1.5, "One quarter"), (5.5, "Whole path")):
        ax.text(x, len(rows) + 3.7, name, ha="center", va="top")
    for r, row in enumerate(ratios):
        for start in (0, 4):
            q = start + int(np.argmax(row[start:start + 4]))
            ax.add_patch(plt.Rectangle((q - .44, r - .42), .88, .84, fill=False, edgecolor="black", linewidth=1.1))
    for g in GROUP_LABEL:
        at = [r for r, (k, _) in enumerate(rows) if k == g]
        ax.text(7.75, np.mean(at), GROUP_LABEL[g], rotation=270 if len(at) > 2 else 0, ha="left", va="center")
    save(fig, "rd-economies-map")


def fig_trajshares():
    import csv
    rows = list(csv.DictReader(open(RESULTS / "e17" / "tables" / "e17-shares.csv", encoding="utf8")))
    groups = [E17_GROUP[r["Input group"]] for r in rows]
    order, names = channel_rows(groups)
    rows = [rows[k] for k in order]
    cols = [("Level", "Level share"), ("Shape", "Shape share")]
    regions = [("Europe", "Europe"), ("Balkans", "Balkans"), ("Latin America", "Latin\nAmerica")]
    w, h = style(0.95, 0.60)
    fig, axes = plt.subplots(1, 2, figsize=(w, h), sharey=True)
    for i, (ax, (title, prefix)) in enumerate(zip(axes, cols)):
        data = np.array([[100 * float(r[f"{prefix} {reg}"]) for reg, _ in regions] for r in rows])
        heatmap_plot(ax, data, x_labels=[lab for _, lab in regions], y_labels=names if i == 0 else None, colorbar=False)
        ax.set_xlabel(f"({'ab'[i]}) {title}")
        channel_rules(ax, groups)
        for r_, row in enumerate(data):
            for q, v in enumerate(row):
                ax.text(q, r_, f"{v:.1f}", ha="center", va="center", color="black" if v > 14 else "white")
    fig.colorbar(ax.images[0], ax=list(axes), pad=0.02, fraction=0.05, label="Share of absolute attribution (%)")
    save(fig, "rd-trajshares")


def fig_lenses():
    d = js(ILL / "e15-lenses.json")
    keep = [1, 2, 3, 4]
    labels = ["Cycle error, Beveridge, h4", "Cycle error, Goodwin, h4", "Flow attribution, relaxation between economies, h1",
              "Flow attribution, circulation within economies, h1"]
    from Unemployment_Forecast_Benchmark.ps_figures import interval_plot
    w, h = style(0.85, 0.42)
    fig, ax = plt.subplots(figsize=(w, h))
    interval_plot(ax, labels, [d["rho"][i] for i in keep], [d["lo"][i] for i in keep], [d["hi"][i] for i in keep],
                  reference=0)
    ax.set_xlabel("Spearman correlation")
    save(fig, "rd-lenses")


def fig_cost():
    t = js(RESULTS / "timing.json")
    bars = [("One seed, data start (fold 2023)", t["seconds_one_seed_data_start"], f"{t['seconds_one_seed_data_start']:.1f} s"),
            ("One seed, zero start (fold 2023)", t["seconds_one_seed_zero_start"], f"{t['seconds_one_seed_zero_start']:.1f} s"),
            ("Fold-2022 replay, comparators and arms", t["replay_fold_2022_seconds"], f"{t['replay_fold_2022_seconds']:.1f} s"),
            ("Full run, three processes (estimate, high)", t["estimate_minutes"]["high"] * 60, f"{t['estimate_minutes']['high']:.1f} min"),
            ("Full run, sequential (estimate, high)", t["estimate_minutes"]["sequential_high"] * 60, f"{t['estimate_minutes']['sequential_high']:.1f} min")]
    w, h = style(1.0, 0.42)
    fig, ax = plt.subplots(figsize=(w, h))
    ys = range(len(bars))
    ax.barh(list(ys), [b[1] for b in bars], color=palette()[0], height=.6)
    for y, b in zip(ys, bars):
        ax.text(b[1] * 1.12, y, b[2], va="center")
    ax.set_xscale("log")
    plain_log(ax.xaxis)
    ax.set_xlim(8, 6000)
    ax.set_yticks(list(ys), [b[0] for b in bars])
    ax.set_ylim(len(bars) - .5, -.5)
    ax.set_xlabel("Wall-clock time on the CPU (s, logarithmic axis)")
    save(fig, "rd-cost")


def fig_trajectories():
    d = js(ILL / "e16-trajectories.json")
    w, h = style(1.0, 0.78)
    fig, axes = plt.subplots(2, 2, figsize=(w, h))
    for i, (ax, (c, e)) in enumerate(zip(axes.ravel(), d.items())):
        name = lambda k: "PSANH" if k == "Hybrid" else k
        preds = {name(k): v for k, v in e["predictions"].items()}
        forecast_plot(ax, e["t_input"], e["y_input"], e["t_output"], e["target"], preds)
        for line in ax.get_lines():
            if line.get_label() == "PSANH":
                line.set_zorder(5)
                line.set_linewidth(line.get_linewidth() * 1.8)
        lo, hi = e["bands"]["Hybrid simultaneous band"]
        ax.fill_between(e["t_output"], lo, hi, color="0.8", alpha=0.6, linewidth=0, zorder=0,
                        label="Simultaneous 90% band for PSANH")
        plo, phi = e["bands"]["Per-horizon intervals (Ec. 10)"]
        centre = np.array(e["predictions"]["Hybrid"])
        ax.errorbar(e["t_output"], centre, yerr=[centre - np.array(plo), np.array(phi) - centre], fmt="none",
                    ecolor="0.35", elinewidth=1.0, capsize=2.5, zorder=4, label="Per-horizon 90% intervals for PSANH")
        ax.set_xlabel(f"({'abcd'[i]}) {c} ({GROUP_LABEL[e['group']].replace(chr(10), ' ')})")
        ax.set_xticks([2022, 2023, 2024])
        if i % 2 == 0:
            ax.set_ylabel("Unemployment rate (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    for ax in axes.ravel():
        ax.get_legend().remove() if ax.get_legend() else None
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0), borderpad=0.1)
    fig.tight_layout()
    save(fig, "rd-trajectories")


PLAIN = {"Own unemployment history": "own unemployment history", "Youth and prime-age unemployment": "youth and prime-age",
         "Participation and employment": "participation", "Long-term share": "long-term share",
         "Education composition": "education composition", "Unemployment by education": "unemployment by education",
         "Flows": "flows", "Country identity": "economy identity", "Break and pandemic flags": "break flags"}




def plain(name):
    base, kind = name.rsplit(" (", 1)
    return f"{ {v: PLAIN[k] for k, v in E17_GROUP.items()}[base]}, {kind.rstrip(')')}"


def fig_ulbiplot():
    d = js(RESULTS / "e31" / "halves.json")["network_biplot"]       # the network's half; panel (b): the average
    coords = np.array(d["coords"])
    grp = np.array(d["group"])
    cols = palette()
    small = 8
    w, h = style(1.0, 0.72)
    fig, axes = plt.subplots(1, 2, figsize=(w, h), gridspec_kw={"width_ratios": [3.0, 1.0]})
    ax = axes[0]
    for j, g in enumerate(("Europe", "Balkans", "Latin America")):
        m = grp == g
        ax.scatter(coords[m, 0], coords[m, 1], s=7, color=cols[j], label=g, linewidths=0)
    span = float(np.ptp(coords, axis=0).max())
    feats = d["features"]
    left, right = coords[:, 0].min() - 4, coords[:, 0].max() + 4
    labels = {-1: [], 1: []}              # names sit in the two margins, clear of the points
    for cname, b in d["biplots"].items():
        centre, arrows = np.array(b["centre"]), np.array(b["arrows"])
        idx = [feats.index(f) for f in b["leading"]]
        scale = 0.3 * span / max(float(np.linalg.norm(arrows[idx], axis=1).max()), 1e-12)
        placed = []                       # arrows pointing the same way share one label: "flows, level and shape"
        for i, f in zip(idx, b["leading"]):
            tip = centre + scale * arrows[i]
            ax.annotate("", xy=tip, xytext=centre, zorder=6,
                        arrowprops=dict(arrowstyle="-|>", color="0.05", lw=1.3, mutation_scale=9, shrinkA=6, shrinkB=0))
            ux = (tip - centre) / max(np.linalg.norm(tip - centre), 1e-9)
            base, kind = plain(f).rsplit(", ", 1)
            for rec in placed:
                if rec["base"] == base and float(ux @ rec["ux"]) > 0.95:
                    rec["kinds"].append(kind)
                    break
            else:
                placed.append(dict(base=base, kinds=[kind], tip=tip, ux=ux, cluster=cname.split()[-1]))
        for rec in placed:
            labels[1 if rec["ux"][0] >= 0 else -1].append(rec)
        ax.text(*centre, cname.split()[-1], ha="center", va="center", fontweight="bold", zorder=7, fontsize=small,
                bbox=dict(boxstyle="circle,pad=0.12", fc="white", ec="0.2", lw=0.6))
    low, high = coords[:, 1].min(), coords[:, 1].max()
    gap = (high - low) / 7.5                # room for a two-line name
    # D's flow arrow points slightly right, but a right-margin leader would cross cluster C's arrow: it is
    # named in the left margin, one line-step below D's other name, so its leader passes under D's long arrow
    d_flows = [r for r in labels[1] if r["cluster"] == "D" and r["base"] == "flows"]
    d_other = [r for r in labels[-1] if r["cluster"] == "D"]
    if d_flows and d_other:
        labels[1] = [r for r in labels[1] if r is not d_flows[0]]
        d_flows[0]["y"] = float(d_other[0]["tip"][1]) - gap
        labels[-1].append(d_flows[0])
    for side, recs in labels.items():
        recs.sort(key=lambda r: float(r.get("y", r["tip"][1])))
        ys = [float(r.get("y", r["tip"][1])) for r in recs]
        for k in range(1, len(ys)):
            ys[k] = max(ys[k], ys[k - 1] + gap)
        shift = max(0.0, ys[-1] - high) if ys else 0.0
        for rec, y in zip(recs, ys):
            text = f"{rec['cluster']}: {rec['base']},\n{' and '.join(sorted(rec['kinds'], reverse=True))}"
            ax.annotate(text, xy=rec["tip"], xytext=(left if side < 0 else right, y - shift), textcoords="data",
                        ha="right" if side < 0 else "left", va="center", fontsize=small, zorder=5,
                        # leaders leave the text's edge facing the points, so they do not cross
                        arrowprops=dict(arrowstyle="-", color="0.6", lw=0.5, shrinkA=1, shrinkB=2,
                                        relpos=(1.0, 0.5) if side < 0 else (0.0, 0.5)))
    pad = 3.0 * float(np.ptp(coords[:, 0]))
    ax.set_xlim(left - 0.17 * pad, right + pad / 2 + 6)     # the left names are shorter
    ax.set_ylim(coords[:, 1].min() - 3.5, coords[:, 1].max() + 0.2)
    ax, whole = axes[1], adopted()["biplot"]
    for j, g in enumerate(("Europe", "Balkans", "Latin America")):
        m = np.array(whole["group"]) == g
        ax.scatter(*np.array(whole["coords"])[m].T, s=7, color=cols[j], linewidths=0)
    ax.set_xlabel("(b) The whole of PSANH,\nits seasonal model included")
    for a in axes:
        a.set_xticks([])
        a.set_yticks([])
        for spine in a.spines.values():
            spine.set_visible(False)       # UMAP has no scale, and the margin names would cross a frame
    axes[0].set_xlabel("(a) PSANH's network: clusters A to C and the inputs that\nlead each one (first UMAP axis across, second up)")
    h0, l0 = axes[0].get_legend_handles_labels()
    fig.legend(h0, l0, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handletextpad=0.2, columnspacing=1.0, markerscale=1.5)
    fig.tight_layout()
    save(fig, "rd-ulbiplot")


ALL = {"rd-loss-terms": fig_loss, "rd-decomposition": fig_decomposition, "rd-examples": fig_examples,
       "rd-profiles": fig_profiles, "rd-contrasts": fig_forest, "rd-ablation": fig_ablation,
       "rd-coverage": fig_coverage, "rd-planes": fig_planes, "rd-shares": fig_shares, "rd-economies-map": fig_economies, "rd-trajshares": fig_trajshares, "rd-lenses": fig_lenses,
       "rd-cost": fig_cost, "rd-trajectories": fig_trajectories, "rd-ulbiplot": fig_ulbiplot}

if __name__ == "__main__":
    import matplotlib.image  # noqa: F401
    for k in (sys.argv[1:] or ALL):
        SCALE["draw"] = 1.0
        ALL[k]()
        for _ in range(6):
            ratio = SCALE["width_pt"] / SCALE["target_pt"]
            if 0.985 <= ratio <= 1.0:
                break
            SCALE["draw"] *= 0.99 / ratio
            ALL[k]()
