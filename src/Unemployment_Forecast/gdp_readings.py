"""Readings of experiments protocol v15 from the fits of `gdp_runs`: E21 (confirmatory), E22 (secondary) and E23-E25
(exploratory). Both hybrids, with and without GDP growth, appear in every table.

    python -m Unemployment_Forecast.gdp_readings e21|e22|e23|e23-tables|e24|e25

E21 comes first and is written once; a second call refuses unless the predictions are byte-identical.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
from pathlib import Path

import numpy as np

from Unemployment_Forecast import attribution as A
from Unemployment_Forecast import channel_shares as CS
from Unemployment_Forecast import gdp_runs as R
from Unemployment_Forecast import heldout as H
from Unemployment_Forecast import readings as Rd
from Unemployment_Forecast import trajectory as T

QUARTERS = tuple(range(2026 * 4, R.FRESH_CUTOFF))
PERIODS = {"2023-2025": range(2023 * 4, 2026 * 4), "2026 Q1-Q3": range(2026 * 4, R.FRESH_CUTOFF)}
WITH, WITHOUT, FLOW = "Hybrid with GDP", "Hybrid without GDP", "Flow model"
LSTNET = "LSTNet (pooled)"
ARM_LABELS = {"current": WITH, "lag": "Hybrid, GDP lagged one quarter", "placebo": "Hybrid, placebo GDP"}
HORIZONS = (1, 2, 3, 4)
#: comparators that receive GDP growth in the GDP run, shown with and without it; the factorial arms receive it too
BOTH = ("Pooled LSTNet", "Ridge with country seasonal effects", "Ridge with country effects")
RECEIVE_GDP = BOTH + H.FACTORIAL
CUTS = (("all", "All economies"),) + tuple((g, g) for g in H.GROUPS)


def with_gdp(label: str) -> str:
    return f"{label} with GDP"


def without_gdp(label: str) -> str:
    return f"{label} without GDP"


def label_gdp(text: str) -> str:
    """Add "with GDP" to every comparator that receives it, in the table rows of a report of the GDP run."""
    out = []
    for line in text.split("\n"):
        if line.startswith("|"):
            for label in RECEIVE_GDP:
                line = line.replace(label, with_gdp(label))
        out.append(line)
    return "\n".join(out)


def fmt_ci(v) -> str:
    return f"[{v[0]:+.3f}, {v[1]:+.3f}]"


def require_e21() -> None:
    R.require_protocol()
    if not (R.where("e21") / "result.json").exists():
        raise SystemExit("E21_FIRST: E21 is scored once before any other reading of 2026")


def write(name: str, summary: dict, tables: dict) -> None:
    out = R.where(name)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    summary = dict(experiment=name.upper(), **summary, **R.stamp())
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for file, text in tables.items():
        (out / "tables" / file).write_text(text)


# ---------------------------------------------------------------- cells and scores

def errors_file(path: Path, by_model: dict) -> None:
    """The errors of every scored cell (shared reporting)."""
    H.write_csv(path, [dict(forecaster=m, country=c, origin=o, h=h, target=T.quarter(o + h), forecast=f, outcome=y,
                            absolute_error=abs(f - y)) for m, cells in by_model.items()
                       for (c, o, h), (f, y) in sorted(cells.items())])


def significance(name: str, pairs: list) -> None:
    """One row per contrast and resampled unit, named as the significance tables name them."""
    rows = []
    for period, a, b, h, d in pairs:
        for unit in ("economy", "quarter"):
            if unit in d:
                rows.append(dict(comparison=f"{name}-{a} minus {b}-{period}-h{h}-{unit}", experiment=name,
                                 test=f"paired bootstrap over {'economies' if unit == 'economy' else 'target quarters'}, "
                                      "2,000 draws, seed 0, two-sided 95% interval (no claim)",
                                 effect_size=d["mean"], effect_size_name="mean paired absolute-error difference (pp)",
                                 ci_low=d[unit][0], ci_high=d[unit][1], n=d["cells"], alpha=H.ALPHA,
                                 correction="none (no claim)", resampled_unit=unit))
    (R.where(name.lower()) / "significance.json").write_text(json.dumps(rows, indent=1) + "\n")

def cells_of(files, model: str, targets) -> dict:
    """{(country, origin, h): (seed-mean forecast, outcome)} of the target quarters `targets`."""
    files = [f for f in files if Path(f).exists()]
    return {k: v for k, v in Rd.seed_mean(files, model).items() if k[1] + k[2] in targets}


def files(name: str, gdp: bool = True) -> list:
    """The `name` file of the held-out folds 2023-2025 and of fold 2026, with or without GDP."""
    root = R.gdp_root() if gdp else H.RESULTS
    return [root / "runs" / str(y) / name for y in H.FOLDS] + [R.run_2026(gdp) / name]


def mae_by_horizon(by_model: dict) -> dict:
    """{h: (common cells, MAE per forecaster)} over the cells every forecaster with that horizon scores."""
    out = {}
    for h in HORIZONS:
        keys = Rd.common_cells(by_model, h)
        if keys:
            out[h] = dict(cells=len(keys), mae={m: Rd.mae(c, keys) for m, c in by_model.items()
                                                if any(k[2] == h for k in c)})
    return out


def paired_difference(by_model: dict, a: str, b: str, h: int, quarters: bool = True):
    """Mean absolute-error difference a - b on their common cells, two-sided 95% intervals of the economy and,
    unless `quarters` is False, the quarter bootstrap (2,000 draws, seed 0)."""
    paired = H.paired_module()
    keys = sorted(k for k in by_model[a] if k[2] == h and k in by_model[b])
    if not keys:
        return None
    diff = [((k[0], k[1]), Rd.abs_error(by_model[a][k]) - Rd.abs_error(by_model[b][k])) for k in keys]
    out = dict(cells=len(diff), mean=sum(v for _, v in diff) / len(diff),
               economy=list(paired.boot(diff, lambda k: k[0])))
    if quarters:
        out["quarter"] = list(paired.boot(diff, lambda k: k[1] + h))
    return out


def mae_table(title: str, table: dict) -> str:
    models = list(dict.fromkeys(m for v in table.values() for m in v["mae"]))
    rows = [[m] + [Rd.num(table[h]["mae"].get(m)) if h in table else "–" for h in HORIZONS] for m in models]
    rows.append(["Common cells"] + [table[h]["cells"] if h in table else 0 for h in HORIZONS])
    return f"### {title}\n\n" + H.table(["Forecaster"] + [f"h={h}" for h in HORIZONS], rows)


def pair_table(title: str, pairs: list) -> str:
    rows = [[period, f"{a} − {b}", h, d["cells"], f"{d['mean']:+.3f}", fmt_ci(d["economy"]),
             fmt_ci(d["quarter"]) if "quarter" in d else "–"] for period, a, b, h, d in pairs]
    return f"### {title}\n\n" + H.table(["Targets", "Difference", "h", "Cells", "Mean (pp)", "Economy bootstrap",
                                         "Quarter bootstrap"], rows)


def pairs_over(cells_by_period: dict, contrasts) -> list:
    out = []
    for period, by_model in cells_by_period.items():
        for a, b in contrasts:
            for h in HORIZONS:
                d = paired_difference(by_model, a, b, h, quarters=not period.startswith("2026"))
                if d:
                    out.append((period, a, b, h, d))
    return out


# ---------------------------------------------------------------- E21

def e21() -> dict:
    """The one confirmatory contrast: hybrid with GDP minus pooled LSTNet with GDP, one quarter, 2026 Q1-Q3."""
    R.require_protocol()
    scored = {"with GDP, predictions": R.run_2026() / "predictions.csv",
              "with GDP, comparators": R.run_2026() / "comparators.csv",
              "without GDP, predictions": R.run_2026(gdp=False) / "predictions.csv"}
    hashes = {k: H.sha256(p) for k, p in scored.items()}
    done = R.where("e21") / "result.json"
    if done.exists():
        result = json.loads(done.read_text())
        if result["sha256"] != hashes:
            raise SystemExit("E21_ALREADY_SCORED: the predictions differ from the ones E21 scored")
        return result
    a = cells_of([scored["with GDP, predictions"]], "final", QUARTERS)
    b = cells_of([scored["with GDP, comparators"]], LSTNET, QUARTERS)
    c = cells_of([scored["without GDP, predictions"]], "final", QUARTERS)
    keys = sorted(k for k in a if k[2] == 1 and k in b)
    diff = [((k[0], k[1]), Rd.abs_error(a[k]) - Rd.abs_error(b[k])) for k in keys]
    draws = H.paired_module().draws(diff, lambda k: k[0])
    from Unemployment_Forecast.gdp_input import EUROPE, LATAM
    panel = EUROPE + LATAM
    quarters = []
    for q in QUARTERS:
        at = [k for k in keys if k[1] + 1 == q]
        here = {k[0] for k in at}
        quarters.append(dict(quarter=T.quarter(q), cells=len(at), economies=len(here),
                             missing=sorted(set(panel) - here), hybrid=Rd.mae(a, at), lstnet=Rd.mae(b, at),
                             difference=Rd.mae(a, at) - Rd.mae(b, at) if at else None,
                             hybrid_without_gdp=Rd.mae(c, [k for k in at if k in c])))
    upper = draws[1899]
    result = dict(experiment="E21", hypothesis="H15", **R.protocol(), n=len(keys),
                  economies=len({k[0] for k in keys}), mean=sum(v for _, v in diff) / len(diff), upper=upper,
                  verdict="supported" if upper < 0 else "not_supported",
                  bootstrap="2,000 draws over economies, seed 0, one-sided upper 95% bound",
                  hybrid=Rd.mae(a, keys), lstnet=Rd.mae(b, keys),
                  hybrid_without_gdp=Rd.mae(c, [k for k in keys if k in c]), quarters=quarters, sha256=hashes,
                  scored_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), git=H.git_state())
    done.parent.mkdir(parents=True, exist_ok=True)
    errors_file(done.parent / "errors.csv", {WITH: {k: a[k] for k in keys}, "Pooled LSTNet with GDP": {k: b[k] for k in keys},
                                             WITHOUT: {k: c[k] for k in keys if k in c}})
    p_value = H.boot_p(draws)
    (done.parent / "significance.json").write_text(json.dumps([dict(
        comparison="E21-H15-lstnet-h1-economy", experiment="E21", hypothesis="H15",
        test="paired bootstrap over economies, 2,000 draws, seed 0, one-sided upper 95% bound",
        statistic=result["mean"], p_value=p_value, p_adjusted=p_value, correction="none (single contrast)",
        effect_size=result["mean"], effect_size_name="mean paired absolute-error difference (pp)", ci_low=None,
        ci_high=upper, n=result["n"], alpha=H.ALPHA, resampled_unit="economy", economies=result["economies"],
        verdict=result["verdict"])], indent=1) + "\n")
    done.write_text(json.dumps(result, indent=1) + "\n")
    md = ("### E21 (H15). Hybrid with GDP minus pooled LSTNet with GDP, one quarter, 2026 Q1-Q3\n\n" +
          H.table(["Cells", "Economies", "Mean difference (pp)", "Economy bootstrap upper bound", "Verdict"],
                  [[result["n"], result["economies"], f"{result['mean']:+.3f}", f"{upper:+.3f}", result["verdict"]]]) +
          "\n### By target quarter (mean absolute error, pp; no bootstrap over three quarters)\n\n" +
          H.table(["Quarter", "Economies", "Hybrid with GDP", "LSTNet with GDP", "Difference",
                   "Hybrid without GDP (descriptive)", "Missing economies"],
                  [[x["quarter"], x["economies"], Rd.num(x["hybrid"]), Rd.num(x["lstnet"]),
                    "–" if x["difference"] is None else f"{x['difference']:+.3f}", Rd.num(x["hybrid_without_gdp"]),
                    " ".join(x["missing"])] for x in quarters]))
    (done.parent / "tables").mkdir(exist_ok=True)
    (done.parent / "tables" / "e21.md").write_text(md)
    return result


# ---------------------------------------------------------------- E22

def forecasters(targets) -> dict:
    """Both hybrids, every comparator and the factorial arms. A comparator that receives GDP growth says so, and the
    pooled LSTNet and both ridges also appear without it, from the frozen held-out runs and the 2026 run without GDP."""
    out = {WITH: cells_of(files("predictions.csv"), "final", targets),
           WITHOUT: cells_of(files("predictions.csv", gdp=False), "final", targets)}
    for label, file, model in H.FORECASTERS[1:]:
        if label in BOTH:
            out[with_gdp(label)] = cells_of(files(file), model, targets)
            out[without_gdp(label)] = cells_of(files(file, gdp=False), model, targets)
        else:
            out[label] = cells_of(files(file), model, targets)
    for arm in H.FACTORIAL:
        out[with_gdp(arm)] = cells_of(files("factorial.csv"), arm, targets)
    return out


def without_gdp_pairs(by: dict) -> list:
    """Hybrid minus pooled LSTNet, neither with GDP, on the 2026 targets, one to four quarters (exploratory)."""
    other = without_gdp("Pooled LSTNet")
    return [("2026 Q1-Q3", WITHOUT, other, h, paired_difference(by, WITHOUT, other, h, quarters=False))
            for h in HORIZONS]


def intervals(gdp: bool) -> dict:
    """E10's conformal intervals of fold 2026, calibrated on every earlier fold of the same model."""
    H.paired_module()                                                   # puts the pipeline on the path
    import uncertainty as u
    dev = R.dev_root() / "final" if gdp else H.PIPELINE / "Results" / "final"
    held = (R.gdp_root() if gdp else H.RESULTS) / "runs"
    rows = u.load_rows(str(dev), str(held), str(R.run_2026(gdp).parent))
    pairs = u.intervals(rows, (R.FRESH,))["conformal, by horizon and group"]
    cuts = {"All": pairs}
    cuts.update({g: [p for p in pairs if p[0]["group"] == g] for g in H.GROUPS})
    cuts.update({f"h={h}": [p for p in pairs if p[0]["h"] == h] for h in HORIZONS})
    out = {}
    for name, part in cuts.items():
        if part:
            coverage, width, _ = u.score(part)
            out[name] = dict(n=len(part), coverage=coverage, width=width)
    return out


def e22() -> dict:
    require_e21()
    by = forecasters(QUARTERS)
    table = mae_by_horizon(by)
    apart = {"Local linear with GDP": cells_of([R.run_2026() / "local_linear_gdp.csv"], R.LOCAL_LINEAR, QUARTERS),
             "Local linear": by["Local linear"], WITH: by[WITH], WITHOUT: by[WITHOUT]}
    pairs = [("2026 Q1-Q3", WITH, WITHOUT, h, paired_difference(by, WITH, WITHOUT, h, quarters=False))
             for h in (1, 4)]
    cover = {WITH: intervals(True), WITHOUT: intervals(False)}
    md = mae_table("E22. Mean absolute error by horizon, 2026 Q1-Q3, common cells (pp)", table)
    md2 = mae_table("E22. Local linear with GDP, reported apart", mae_by_horizon(apart))
    md3 = pair_table("E22. Hybrid with against without GDP (economy bootstrap, two-sided 95%)",
                     [p for p in pairs if p[4]])
    fair = without_gdp_pairs(by)
    md3 += "\n" + pair_table("E22. Hybrid without GDP minus pooled LSTNet without GDP (exploratory, post hoc, no claim; "
                             "economy bootstrap, two-sided 95%)", fair)
    md4 = "### E22. 90% conformal intervals, 2026 Q1-Q3\n\n" + H.table(
        ["Model", "Cut", "Outcomes", "Coverage", "Mean width"],
        [[m, cut, v["n"], f"{v['coverage']:.3f}", f"{v['width']:.3f}"] for m, c in cover.items() for cut, v in c.items()])
    summary = dict(reading="secondary, no claim", mae=table, local_linear_apart=mae_by_horizon(apart),
                   paired={h: d for _, _, _, h, d in pairs},
                   paired_without_gdp_exploratory={h: d for _, _, _, h, d in fair}, intervals=cover)
    write("e22", summary, {"e22-mae.md": md, "e22-local-linear.md": md2, "e22-paired.md": md3, "e22-coverage.md": md4})
    errors_file(R.where("e22") / "errors.csv", dict(by, **{"Local linear with GDP": apart["Local linear with GDP"]}))
    significance("E22", [p for p in pairs if p[4]] + fair)
    return summary


# ---------------------------------------------------------------- E23

def point_at_gdp():
    """Point the existing reports at the GDP run; returns the call that restores them."""
    saved = H.RESULTS, H.DEV_RESULTS
    H.RESULTS, H.DEV_RESULTS = R.gdp_root(), R.dev_root()

    def restore():
        H.RESULTS, H.DEV_RESULTS = saved
    return restore


def beside(gdp: Path, record: Path, out: Path) -> list:
    """Every table of the GDP run with the table on record of the same name under it."""
    out.mkdir(parents=True, exist_ok=True)
    names = []
    for folder in ("tables", "e16/tables", "e17/tables", "e18/tables", "e19/tables", "e20/tables"):
        for f in sorted((gdp / folder).glob("*.md")):
            old = record / folder / f.name
            text = "## With GDP growth\n\n" + label_gdp(f.read_text()) + "\n## Without GDP growth (on record)\n\n" + \
                   (old.read_text() if old.exists() else "No table on record.\n")
            (out / f.name).write_text(text)
            names.append(f.name)
    return names


def e23() -> dict:
    """E10-E12 and E14-E20 repeated with GDP, each by its own code, then both versions side by side."""
    R.require_protocol()
    record = H.RESULTS
    (R.gdp_root() / "e20").mkdir(parents=True, exist_ok=True)
    shutil.copytree(record / "e20" / "raw", R.gdp_root() / "e20" / "raw", dirs_exist_ok=True)
    shutil.copyfile(record / "e20" / "raw-manifest.json", R.gdp_root() / "e20" / "raw-manifest.json")
    restore = point_at_gdp()
    try:
        H.GROUP_OF.clear()
        verdicts = dict(E10_to_E15=H.report(planes=False), E16=T.report(), E17=A.report())
        Rd.e18()
        Rd.e19()
        Rd.e20()
    finally:
        restore()
    summary = dict(reading="exploratory; the verdicts of E10-E12 without GDP stay on record", targets="2023-2025",
                   verdicts_with_gdp=verdicts, **R.stamp())
    (R.where("e23") / "summary.json").write_text(json.dumps(dict(experiment="E23", **summary), indent=1) + "\n")
    e23_tables()
    return verdicts


def e14_shares(root: Path) -> dict:
    """E14's unrounded shares (fractions) of the run under `root`, for all economies and per group of economies."""
    H.load_groups()
    names, shares = H.attribution_shares([root / "runs" / str(y) / "shapley.npz" for y in H.FOLDS])
    return dict(groups=[str(g) for g in names], **shares)


def channel_shares_of(shares: dict, cut: str, renormalised: bool = False) -> tuple:
    """(channels, percentage shares by horizon) of one cut of an E14 share file, optionally without country identity."""
    groups, values = shares["groups"], np.asarray(shares[cut], dtype=float)
    if renormalised:
        groups, values = CS.renormalise(groups, values)
    return CS.channel_totals(groups, 100 * values)


def channel_table(gdp: Path, record: Path) -> str:
    """E14's shares summed by economic channel, with and without country identity, for both versions."""
    out = []
    for version, root in (("With GDP growth", gdp), ("Without GDP growth (on record)", record)):
        shares = e14_shares(root)
        out.append(f"## {version}\n")
        for renormalised, how in ((False, "all channels"), (True, "without country identity, renormalised")):
            for cut, name in CUTS:
                channels, values = channel_shares_of(shares, cut, renormalised)
                out.append(f"### {name}, {how} (%)\n\n" + H.table(
                    ["Channel"] + [f"h={h}" for h in HORIZONS],
                    [[c] + [f"{v:.1f}" for v in row] for c, row in zip(channels, values)]))
    return "\n".join(out)


def e23_tables() -> dict:
    """Every table of E23 from the stored predictions, attributions and reports. No fit and no verdict."""
    record, targets = H.RESULTS, PERIODS["2023-2025"]
    by = forecasters(targets)
    apart = {"Local linear with GDP": cells_of([R.gdp_root() / "runs" / str(y) / "local_linear_gdp.csv"
                                                for y in H.FOLDS], R.LOCAL_LINEAR, targets),
             "Local linear": by["Local linear"], WITH: by[WITH], WITHOUT: by[WITHOUT]}
    both = pairs_over({"2023-2025": by}, [(WITH, WITHOUT)])
    head = {"e23-mae.md": mae_table("E23. Mean absolute error by horizon, 2023-2025, common cells (pp)",
                                    mae_by_horizon(by)),
            "e23-local-linear.md": mae_table("E23. Local linear with GDP, reported apart", mae_by_horizon(apart)),
            "e23-paired.md": pair_table("E23. Hybrid with against without GDP (two-sided 95%)", both),
            "e23-channels.md": channel_table(R.gdp_root(), record)}
    out = R.where("e23")
    names = beside(R.gdp_root(), record, out / "tables")
    for file, text in head.items():
        (out / "tables" / file).write_text(text)
    # the stored wording of the GDP run's E17 names its own number of groups
    e17 = R.gdp_root() / "e17" / "summary.json"
    stored = json.loads(e17.read_text())
    stored["readings"] = A.readings_for([g for g, _, _ in A.GROUP_ROWS + (A.GDP_ROW,)])
    A._dump(e17, stored)
    summary = json.loads((out / "summary.json").read_text())
    summary.update(mae={str(h): v for h, v in mae_by_horizon(by).items()},
                   paired=[dict(h=h, **d) for _, _, _, h, d in both], tables=names)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    errors_file(out / "errors.csv", dict(by, **{"Local linear with GDP": apart["Local linear with GDP"]}))
    significance("E23", both)
    return dict(written="e23-tables")


# ---------------------------------------------------------------- E24

def arm_cells(targets) -> dict:
    out = {WITHOUT: cells_of(files("predictions.csv", gdp=False), "final", targets),
           WITH: cells_of(files("predictions.csv"), "final", targets)}
    for arm in R.ARMS:
        out[ARM_LABELS[arm]] = cells_of([R.fold_path(arm, y) / "predictions.csv" for y in R.ARM_FOLDS], "final",
                                        targets)
    return out


def e24() -> dict:
    require_e21()
    by = {name: arm_cells(targets) for name, targets in PERIODS.items()}
    lagged, placebo = ARM_LABELS["lag"], ARM_LABELS["placebo"]
    pairs = pairs_over(by, [(WITH, WITHOUT), (lagged, WITHOUT), (placebo, WITHOUT), (WITH, placebo)])
    md = "\n".join(mae_table(f"E24. Mean absolute error by horizon, {name}, common cells (pp)", mae_by_horizon(c))
                   for name, c in by.items())
    md += ("\nThe development pilot (datasets/gdp-pilot/Results/summary.md) is reported with these: its inclusion "
           "rule, written before it ran, was not met, because the gain was not established with the lagged series "
           "and the placebo did as well.\n")
    summary = dict(reading="exploratory sensitivity", mae={n: mae_by_horizon(c) for n, c in by.items()},
                   paired=[dict(targets=p, a=a, b=b, h=h, **d) for p, a, b, h, d in pairs],
                   pilot_summary_sha256=H.sha256(R.PILOT / "Results" / "summary.md"))
    write("e24", summary, {"e24-mae.md": md, "e24-paired.md": pair_table("E24. Paired differences (two-sided 95%)",
                                                                         pairs)})
    errors_file(R.where("e24") / "errors.csv", {f"{m} ({n})": c for n, cells in by.items() for m, c in cells.items()})
    significance("E24", pairs)
    return summary


# ---------------------------------------------------------------- E25

def e25() -> dict:
    require_e21()
    flows = [R.where("e25") / "flow" / str(y) / "predictions.csv" for y in R.ARM_FOLDS]
    by = {}
    for name, targets in PERIODS.items():
        by[name] = {FLOW: cells_of(flows, "flow model", targets),
                    WITH: cells_of(files("predictions.csv"), "final", targets),
                    WITHOUT: cells_of(files("predictions.csv", gdp=False), "final", targets)}
        for label, file, model in H.FORECASTERS:
            if label in ("SARIMA regression", "Local linear", "Persistence"):
                by[name][label] = cells_of(files(file), model, targets)
    pairs = pairs_over(by, [(FLOW, other) for other in (WITH, WITHOUT, "SARIMA regression", "Local linear",
                                                        "Persistence")])
    md = "\n".join(mae_table(f"E25. Mean absolute error by horizon, {name}, common cells (pp)", mae_by_horizon(c))
                   for name, c in by.items())
    md += ("\nAn adaptation of Barnichon and Garda (2016): no vacancies, GDP or benefit claims, quarterly linked "
           "transition rates, a departure from the authors' United Kingdom estimates at four quarters, and no Latin "
           "American economy.\n")
    economies = {n: sorted({k[0] for k in c[FLOW]}) for n, c in by.items()}
    summary = dict(reading="exploratory comparison", economies=economies,
                   mae={n: mae_by_horizon(c) for n, c in by.items()},
                   paired=[dict(targets=p, a=a, b=b, h=h, **d) for p, a, b, h, d in pairs])
    write("e25", summary, {"e25-mae.md": md, "e25-paired.md": pair_table("E25. Flow model minus each (two-sided 95%)",
                                                                         pairs)})
    errors_file(R.where("e25") / "errors.csv", {f"{m} ({n})": c for n, cells in by.items() for m, c in cells.items()})
    significance("E25", pairs)
    return summary


def main(argv=None):
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    a = argparse.ArgumentParser(prog="Unemployment_Forecast.gdp_readings", description="readings of protocol v15")
    a.add_argument("experiment", choices=("e21", "e22", "e23", "e23-tables", "e24", "e25"),
                   help="e21: the one confirmatory contrast, written once (run it first); e22: the rest of 2026; "
                        "e23: E10-E20 with GDP beside the record; e23-tables: only its tables, "
                        "from the stored files (no fit); e24: lagged and placebo GDP; e25: the flow model")
    o = a.parse_args(argv)
    result = {"e21": e21, "e22": e22, "e23": e23, "e23-tables": e23_tables, "e24": e24, "e25": e25}[o.experiment]()
    print(json.dumps(result if o.experiment in ("e21", "e23") else dict(written=o.experiment), indent=1))


if __name__ == "__main__":
    main()
