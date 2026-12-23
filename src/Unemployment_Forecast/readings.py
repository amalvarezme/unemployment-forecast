"""E18-E20 of experiments protocol v14: exploratory, post-hoc readings asked for by a coauthor's review.

No reading is confirmatory, none changes a verdict of E10-E17 and none supports a claim of the paper.

- E18 re-reads the stored held-out predictions by economy and translates the hybrid's errors into persons.
- E19 reads the errors by target-quarter episode. Folds 2008-2011 are new, fitted by the frozen code path
  (`datasets/mixed-panel`, imported through `heldout.pipeline`). `e19-control` refits every development fold
  2012-2022 through that same path: a stored forecaster and fold within 0.001 pp is read as stored, any other is
  read from the refit under `Results/e19/folds/<year>/`, so no stored forecast that the code does not reproduce
  enters a reading. `e19` refuses without that record.
- E20 compares the annual change implied by each forecaster's four forecasts from origin Y-1 Q4 with the World
  Economic Outlook projections (series LUR, read through DBnomics). The raw vintages are not committed: the
  redistribution terms of the Fund's data have not been checked.

Commands (target interpreter, from the repository root, with PYTHONPATH=src):
    python -m Unemployment_Forecast.readings e18                       errors by economy and in persons
    python -m Unemployment_Forecast.readings e19-control [--jobs N]    folds 2012-2022 refitted, compared (0.001 pp)
    python -m Unemployment_Forecast.readings e19-folds [--fold Y ...] [--jobs N]   new folds 2008-2011
    python -m Unemployment_Forecast.readings e19                       errors by episode
    python -m Unemployment_Forecast.readings e20-fetch                 download the six WEO vintages, with a manifest
    python -m Unemployment_Forecast.readings e20                       annual changes beside the Fund's projections
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
import statistics
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

from Unemployment_Forecast import heldout as H
from Unemployment_Forecast import trajectory as T

PROTOCOL = "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v14.md"
HORIZONS = (1, 2, 3, 4)
HYBRID = "Hybrid"
NEW_FOLDS = (2008, 2009, 2010, 2011)
CONTROL_FOLD = 2012
#: forecaster label -> model name in the stored files (the labels and order of `heldout.FORECASTERS`)
MODELS = {label: model for label, _, model in H.FORECASTERS}
#: development folder of datasets/mixed-panel/Results that stores each forecaster on folds 2012-2022
DEV_FOLDER = {HYBRID: "final", "Pooled LSTNet": "lstnet", "Ridge with country seasonal effects": "seasonal",
              "Ridge with country effects": "seasonal", "Local linear": "rolling", "SARIMA regression": "rolling",
              "Seasonal naive": "rolling", "Persistence": "rolling"}
EPISODES = (("Great Recession", 2008, 2009), ("Euro-area debt crisis", 2011, 2013), ("Calm 2014-2019", 2014, 2019),
            ("Pandemic", 2020, 2021), ("Held-out 2023-2025", 2023, 2025))
YEARS = (2023, 2024, 2025)
VINTAGES = ("2022-10", "2023-04", "2023-10", "2024-04", "2024-10", "2025-04")
WEO_URL = "https://api.db.nomics.world/v22/series/IMF/WEO:{}"
FUND = {"IMF April of Y": "04", "IMF October of Y-1": "10"}


# ---------------------------------------------------------------- shared readers and scores

def read_csv(path: Path) -> list:
    with open(path) as fh:
        return list(csv.DictReader(fh))


def seed_mean(files, model: str) -> dict:
    """{(country, origin, h): (seed-mean forecast, outcome)} over `files`; a missing forecast or outcome is skipped."""
    pred, y = defaultdict(list), {}
    for f in files:
        for r in read_csv(f):
            if r["model"] == model and r["pred"] != "" and r["y"] != "":
                k = (r["country"], int(r["origin"]), int(r["h"]))
                pred[k].append(float(r["pred"]))
                y[k] = float(r["y"])
    return {k: (sum(v) / len(v), y[k]) for k, v in pred.items()}


def abs_error(cell) -> float:
    return abs(cell[0] - cell[1])


def mae(cells: dict, keys) -> float:
    return float(np.mean([abs_error(cells[k]) for k in keys])) if keys else None


def common_cells(by_model: dict, h: int) -> list:
    """Cells of horizon `h` that every forecaster with any cell at that horizon scores."""
    sets = [{k for k in cells if k[2] == h} for cells in by_model.values()]
    sets = [s for s in sets if s]
    return sorted(set.intersection(*sets)) if sets else []


def groups() -> dict:
    if not H.GROUP_OF:
        H.load_groups()
    return H.GROUP_OF


def out_dir(name: str) -> Path:
    return H.RESULTS / name


def write_report(name: str, summary: dict, tables: dict) -> None:
    out = out_dir(name)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    summary = dict(protocol=PROTOCOL, experiment=name.upper(), reading="exploratory and post-hoc; decides nothing",
                   **summary, git=H.git_state(), module=H.sha256(Path(__file__)),
                   finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for file, text in tables.items():
        (out / "tables" / file).write_text(text)


def num(v, digits=3) -> str:
    return "–" if v is None else f"{v:.{digits}f}"


# ---------------------------------------------------------------- E18: by economy and in persons

def economy_readings(by_model: dict, h: int) -> dict:
    """Per economy at horizon `h`: each forecaster's MAE on its own cells (EC1), and the hybrid against each
    comparator on the cells both score (EC2)."""
    at_h = {m: {k: v for k, v in cells.items() if k[2] == h} for m, cells in by_model.items()}
    out = {}
    for c in sorted({k[0] for cells in at_h.values() for k in cells}):
        own, versus = {}, {}
        for m, cells in at_h.items():
            keys = [k for k in cells if k[0] == c]
            if keys:
                own[m] = dict(mae=mae(cells, keys), cells=len(keys))
        for m, cells in at_h.items():
            shared = sorted(k for k in cells if k[0] == c and k in at_h[HYBRID])
            if m != HYBRID and shared:
                versus[m] = dict(cells=len(shared), hybrid=mae(at_h[HYBRID], shared), comparator=mae(cells, shared))
        out[c] = dict(own=own, versus=versus)
    return out


def count_wins(readings: dict, comparator: str) -> dict:
    pairs = [r["versus"][comparator] for r in readings.values() if comparator in r["versus"]]
    lower = sum(p["hybrid"] < p["comparator"] - 1e-12 for p in pairs)
    higher = sum(p["comparator"] < p["hybrid"] - 1e-12 for p in pairs)
    return dict(economies=len(pairs), hybrid_lower=lower, comparator_lower=higher, ties=len(pairs) - lower - higher)


def mean_labour_force(panel: list, window: tuple) -> dict:
    """Mean labour force 15+ (lf15, thousands) of each economy over the quarters of `window` that report it."""
    values = defaultdict(list)
    for r in panel:
        if window[0] <= int(r["quarter"]) < window[1] and r["lf15"] not in ("", None):
            values[r["country"]].append(float(r["lf15"]))
    return {c: dict(thousands=sum(v) / len(v), quarters=len(v)) for c, v in values.items()}


def persons(mae_pp: float, labour_force_thousands: float) -> float:
    """Thousands of persons: an error in percentage points of the labour force held at its mean."""
    return mae_pp / 100 * labour_force_thousands


def heldout_cells() -> dict:
    files = {label: (file, model) for label, file, model in H.FORECASTERS}
    return {label: H.forecasts(file, model) for label, (file, model) in files.items()}


def e18() -> dict:
    cells, group_of = heldout_cells(), groups()
    by_h = {h: economy_readings(cells, h) for h in HORIZONS}
    wins = {h: {m: count_wins(by_h[h], m) for m in MODELS
                if m != HYBRID and count_wins(by_h[h], m)["economies"]} for h in HORIZONS}
    by_group = {}
    for h in HORIZONS:
        by_group[h] = {}
        for g in H.GROUPS:
            by_group[h][g] = {}
            for m in MODELS:
                keys = [k for k in cells[m] if k[2] == h and group_of[k[0]] == g]
                if keys:
                    by_group[h][g][m] = dict(mae=mae(cells[m], keys), cells=len(keys),
                                             economies=len({k[0] for k in keys}))
    lf = mean_labour_force(read_csv(H.PIPELINE / "panel.csv"), H.WINDOW)
    people = {}
    for h in HORIZONS:
        rows = {c: dict(group=group_of[c], mae_pp=r["own"][HYBRID]["mae"], cells=r["own"][HYBRID]["cells"],
                        labour_force_thousands=lf[c]["thousands"], labour_force_quarters=lf[c]["quarters"],
                        error_thousands=persons(r["own"][HYBRID]["mae"], lf[c]["thousands"]))
                for c, r in by_h[h].items()}
        errors = [r["error_thousands"] for r in rows.values()]
        people[h] = dict(economies=rows, panel_total_thousands=sum(errors),
                         panel_median_thousands=statistics.median(errors), panel_economies=len(rows))
    summary = dict(window=["2023Q1", "2025Q4"], scoring="seed-mean forecast", by_economy=by_h,
                   economy_wins=wins, by_group=by_group, persons=people)

    md = ["### E18, EC1. Held-out mean absolute error by economy (pp; cells in parentheses)", ""]
    for h in HORIZONS:
        present = [m for m in MODELS if any(m in r["own"] for r in by_h[h].values())]
        lines = [[c, group_of[c]] + [f"{num(r['own'][m]['mae'])} ({r['own'][m]['cells']})" if m in r["own"] else "–"
                                     for m in present] for c, r in by_h[h].items()]
        lines += [[f"**{g}**", ""] + [f"{num(v[m]['mae'])} ({v[m]['cells']})" if m in v else "–" for m in present]
                  for g, v in by_group[h].items()]
        md += [f"#### h = {h}", "", H.table(["Economy", "Group"] + present, lines)]
    ec2 = ["### E18, EC2. Economies where the hybrid's error is lower, on common cells (no test)", "",
           H.table(["h", "Comparator", "Economies", "Hybrid lower", "Comparator lower", "Ties"],
                   [[h, m, w["economies"], w["hybrid_lower"], w["comparator_lower"], w["ties"]]
                    for h, v in wins.items() for m, w in v.items()])]
    ec3 = ["### E18, EC3. Hybrid error in thousands of persons (MAE times the mean labour force 15+, 2023-2025)", "",
           "An accounting translation that holds the labour force at its observed mean, not a forecast of the number "
           "of unemployed.", "",
           H.table(["Economy", "Group", "Labour force (thousands)", "Quarters"] + [f"h={h}" for h in HORIZONS],
                   [[c, group_of[c], f"{lf[c]['thousands']:.1f}", lf[c]["quarters"]] +
                    [f"{people[h]['economies'][c]['error_thousands']:.1f}" for h in HORIZONS]
                    for c in people[1]["economies"]] +
                   [["**Panel total**", "", "", ""] + [f"{people[h]['panel_total_thousands']:.1f}" for h in HORIZONS],
                    ["**Panel median**", "", "", ""] + [f"{people[h]['panel_median_thousands']:.1f}" for h in HORIZONS]])]
    write_report("e18", summary, {"e18-economies.md": "\n".join(md), "e18-counts.md": "\n".join(ec2),
                                  "e18-persons.md": "\n".join(ec3)})
    return summary


# ---------------------------------------------------------------- E19: folds

def fit_fold(ns, year: int, out: Path) -> dict:
    """The frozen hybrid (data start, three seeds) by `final.train`, and the comparators of E10 called as
    `heldout.run_fold` calls them; writes predictions.csv, comparators.csv and run.json."""
    t0 = time.time()
    assert ns.final.INIT is True and ns.final.ARM == T.ARM
    d = ns.sz.prepare()
    s = ns.final.setup(d, year)
    b = ns.ph.tensors(d, s["ev"], s["stats"], d["y"])
    rows, epochs = [], {}
    for seed in ns.m.SEEDS:
        net, chosen = ns.final.train(d, s, seed)
        with ns.torch.no_grad():
            ns.final.emit(d, year, s, "final", seed, net.forward_all(*b[:7]).numpy(), chosen, rows)
        epochs[seed] = chosen
    panel = ns.m.load()
    dm = ns.m.samples(panel, ns.m.RATES + ns.m.STRUCTURE + ns.m.FLOWS)
    comp = ns.m.evaluate(panel, dm, year, encoders=())
    arms, ns.sz.ARMS = ns.sz.ARMS, ()
    try:
        comp += ns.sz.evaluate(d, year)
    finally:
        ns.sz.ARMS = arms
    comp += ns.lstnet.evaluate(d, year)
    out.mkdir(parents=True, exist_ok=True)
    H.write_csv(out / "predictions.csv", rows)
    H.write_csv(out / "comparators.csv", comp)
    economies = lambda idx: sorted({d["keys"][k][0] for k in idx})
    meta = dict(fold=year, cutoff=ns.m.CUTOFF, arm=ns.final.ARM, seeds=list(ns.m.SEEDS), epochs=epochs,
                kappa2=s["kappa2"], training_samples=int(len(s["tr"])), training_economies=economies(s["tr"]),
                evaluated_economies=economies(s["ev"]), inner_validation_economies=economies(s["iva"]),
                seconds=round(time.time() - t0, 1), threads=ns.torch.get_num_threads(), git=H.git_state(),
                module=H.sha256(Path(__file__)),
                finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    (out / "run.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def fold_dir(year: int) -> Path:
    return out_dir("e19") / "folds" / str(year)


def fold_worker(year: int, out: str) -> dict:
    return fit_fold(H.pipeline(H.WINDOW[1]), year, Path(out))


def run_folds(folds, jobs: int) -> list:
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=min(jobs, len(folds)),
                             mp_context=multiprocessing.get_context("spawn")) as ex:
        return list(ex.map(fold_worker, folds, [str(fold_dir(y)) for y in folds]))


def stored_cells(path: Path, model: str) -> dict:
    """{(seed, country, origin, h): forecast} of one model in a stored predictions file."""
    return {(int(r["seed"]), r["country"], int(r["origin"]), int(r["h"])): float(r["pred"])
            for r in read_csv(path) if r["model"] == model and r["pred"] != ""}


def compare_fold(label: str, year: int) -> dict:
    """The stored development predictions of one forecaster and fold against the refit under `fold_dir`. Admitted
    only when both hold the same cells and no forecast differs by more than the tolerance."""
    model = MODELS[label]
    ours = stored_cells(fold_dir(year) / ("predictions.csv" if label == HYBRID else "comparators.csv"), model)
    stored = stored_cells(H.PIPELINE / "Results" / DEV_FOLDER[label] / str(year) / "predictions.csv", model)
    rep = T.compare_cells(ours, stored)
    rep["extra_cells"] = len(set(ours) - set(stored))
    rep["admitted"] = rep["admitted"] and rep["extra_cells"] == 0
    return rep


def control(jobs: int = 6) -> dict:
    """Every development fold refitted by the path of the new folds and compared with the stored predictions. The
    hybrid on fold 2012 decides whether the new folds are trusted; the rest decides which file E19 reads."""
    run_folds(T.DEV_FOLDS, jobs)
    folds = {str(y): {label: compare_fold(label, y) for label in MODELS} for y in T.DEV_FOLDS}
    first = folds[str(CONTROL_FOLD)][HYBRID]
    rep = dict(tolerance_pp=T.TOLERANCE, decides=f"{HYBRID}, fold {CONTROL_FOLD}", admitted=first["admitted"],
               read_from_refit={label: [y for y in T.DEV_FOLDS if not folds[str(y)][label]["admitted"]]
                                for label in MODELS}, folds=folds)
    (out_dir("e19") / "control.json").write_text(json.dumps(rep, indent=1) + "\n")
    lines = [[label] + [f"{folds[str(y)][label]['largest_deviation']:.4f}" +
                        ("" if folds[str(y)][label]["admitted"] else " refit") for y in T.DEV_FOLDS]
             for label in MODELS]
    (out_dir("e19") / "tables").mkdir(parents=True, exist_ok=True)
    (out_dir("e19") / "tables" / "e19-control.md").write_text(
        "### E19. Stored development forecasts against the frozen code path (largest deviation, pp)\n\n"
        "`refit`: outside 0.001 pp, so E19 reads the refit under `folds/<year>/`.\n\n" +
        H.table(["Forecaster"] + [str(y) for y in T.DEV_FOLDS], lines))
    return rep


# ---------------------------------------------------------------- E19: reading

def episode_of(target: int):
    """The episode of a target quarter (index 4 * year + quarter - 1), or None."""
    year = target // 4
    return next((name for name, first, last in EPISODES if first <= year <= last), None)


def in_episode(cells: dict, name: str) -> dict:
    return {k: v for k, v in cells.items() if episode_of(k[1] + k[2]) == name}


def development_file(label: str, year: int, record: dict) -> Path:
    """The file E19 reads for one forecaster and development fold: the stored one only when its control passed."""
    entry = record.get("folds", {}).get(str(year), {}).get(label)
    if entry is None:
        raise SystemExit(f"E19_CONTROL_MISSING: no control of {label} on fold {year}; run e19-control")
    if entry["admitted"]:
        return H.PIPELINE / "Results" / DEV_FOLDER[label] / str(year) / "predictions.csv"
    path = fold_dir(year) / ("predictions.csv" if label == HYBRID else "comparators.csv")
    if not path.exists():
        raise SystemExit(f"E19_STORED_FOLD_REFUSED: {label} on fold {year} failed its control and has no refit")
    return path


def development_files(label: str, record: dict) -> list:
    new = "predictions.csv" if label == HYBRID else "comparators.csv"
    held = [H.RESULTS / "runs" / str(y) / new for y in H.FOLDS]
    return ([fold_dir(y) / new for y in NEW_FOLDS] +
            [development_file(label, y, record) for y in T.DEV_FOLDS] + held)


def episode_cells(record: dict) -> dict:
    """Every forecaster's seed-mean cells over folds 2008-2025. A cell is kept only from the fold of its target
    year, which every file already respects."""
    return {label: seed_mean(development_files(label, record), model) for label, model in MODELS.items()}


def episode_readings(cells: dict) -> dict:
    paired = H.paired_module()
    out = {}
    for name, first, last in EPISODES:
        mine = {m: in_episode(c, name) for m, c in cells.items()}
        out[name] = {}
        for h in HORIZONS:
            keys = common_cells(mine, h)
            have = {m: {k[0] for k in c if k[2] == h} for m, c in mine.items()}
            everyone = set().union(*have.values())
            models = {}
            for m, c in mine.items():
                own = [k for k in c if k[2] == h]
                if own:
                    models[m] = dict(mae=mae(c, keys), own_mae=mae(c, own), own_cells=len(own),
                                     own_economies=len(have[m]), missing_economies=sorted(everyone - have[m]))
            entry = dict(common_cells=len(keys), common_economies=len({k[0] for k in keys}), forecasters=models)
            if h in (1, 4) and keys:
                entry["paired"] = {}
                for m in models:
                    if m == HYBRID:
                        continue
                    diff = [((k[0], k[1]), abs_error(mine[HYBRID][k]) - abs_error(mine[m][k])) for k in keys]
                    entry["paired"][m] = dict(difference=sum(v for _, v in diff) / len(diff),
                                              quarter_bootstrap=list(paired.boot(diff, lambda k: k[1] + h)),
                                              economy_bootstrap=list(paired.boot(diff, lambda k: k[0])))
            out[name][h] = entry
    return out


def e19() -> dict:
    control_file = out_dir("e19") / "control.json"
    if not control_file.exists() or not json.loads(control_file.read_text())["admitted"]:
        raise SystemExit("E19_CONTROL_MISSING: run e19-control; new folds are not trusted without an admitted control")
    record = json.loads(control_file.read_text())
    runs = {y: json.loads((fold_dir(y) / "run.json").read_text()) for y in NEW_FOLDS}
    readings = episode_readings(episode_cells(record))
    new = {y: dict(evaluated=r["evaluated_economies"], training=r["training_economies"],
                   without_inner_target=sorted(set(r["evaluated_economies"]) - set(r["inner_validation_economies"])),
                   without_training=sorted(set(r["evaluated_economies"]) - set(r["training_economies"])),
                   training_samples=r["training_samples"], seconds=r["seconds"]) for y, r in runs.items()}
    summary = dict(episodes={n: [f"{a}Q1", f"{b}Q4"] for n, a, b in EPISODES}, scoring="seed-mean forecast",
                   limits=["The hybrid was selected on folds 2012-2022: its errors there are optimistic.",
                           "Folds 2008-2011 took no part in that selection; the design was chosen knowing later data "
                           "and their training series are short.",
                           "Pandemic targets carry no reduced weight before they are observed."],
                   control=record, new_folds=new, readings=readings)
    limits = " ".join(summary["limits"])
    md = ["### E19, TB1. Mean absolute error by episode on common cells (pp)", "", limits, ""]
    for h in HORIZONS:
        lines = [[name, m, num(v["mae"]), r[h]["common_cells"], r[h]["common_economies"], num(v["own_mae"]),
                  v["own_cells"], v["own_economies"], " ".join(v["missing_economies"])]
                 for name, r in readings.items() for m, v in r[h]["forecasters"].items()]
        md += [f"#### h = {h}", "", H.table(["Episode", "Forecaster", "MAE (common)", "Common cells",
                                             "Common economies", "MAE (own cells)", "Own cells", "Own economies",
                                             "Missing economies"], lines)]
    ci = lambda v: f"[{v[0]:+.3f}, {v[1]:+.3f}]"
    tb2 = ["### E19, TB2. Hybrid minus comparator, absolute error on common cells (negative favours the hybrid)", "",
           "Two-sided 95% intervals, 2,000 draws, seed 0. They decide nothing. " + limits, "",
           H.table(["Episode", "h", "Comparator", "Difference", "Quarter bootstrap", "Economy bootstrap"],
                   [[name, h, m, f"{v['difference']:+.3f}", ci(v["quarter_bootstrap"]), ci(v["economy_bootstrap"])]
                    for name, r in readings.items() for h in (1, 4) for m, v in r[h].get("paired", {}).items()])]
    write_report("e19", summary, {"e19-mae.md": "\n".join(md), "e19-paired.md": "\n".join(tb2)})
    return summary


# ---------------------------------------------------------------- E20: the Fund's projections

def raw_dir() -> Path:
    return out_dir("e20") / "raw"


def vintage_url(vintage: str) -> str:
    query = urllib.parse.urlencode({"limit": 1000, "observations": 1,
                                    "dimensions": json.dumps({"weo-subject": ["LUR"]}, separators=(",", ":"))})
    return WEO_URL.format(vintage) + "?" + query


def fetch() -> dict:
    raw_dir().mkdir(parents=True, exist_ok=True)
    files = []
    for v in VINTAGES:
        url = vintage_url(v)
        request = urllib.request.Request(url, headers={"User-Agent": "research-client"})
        with urllib.request.urlopen(request, timeout=120) as response:
            body = response.read()
        stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
        parse_vintage(json.loads(body))                                   # refuse a truncated or malformed answer
        path = raw_dir() / f"{v}.json"
        path.write_bytes(body)
        files.append(dict(vintage=v, file=f"raw/{v}.json", url=url, retrieved_utc=stamp, sha256=H.sha256(path),
                          bytes=len(body)))
    manifest = dict(source="IMF World Economic Outlook, series LUR, through DBnomics",
                    redistribution="terms not checked: raw files are not committed", files=files)
    (out_dir("e20") / "raw-manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def parse_vintage(payload: dict) -> dict:
    """{country: {year: rate}} of one DBnomics answer; 'NA' and null are absent, never zero."""
    series = payload["series"]
    if not series["docs"] or series["num_found"] > len(series["docs"]):
        raise SystemExit(f"E20_INCOMPLETE_VINTAGE: {len(series['docs'])} of {series['num_found']} series")
    return {s["dimensions"]["weo-country"]: {int(p): float(v) for p, v in zip(s["period"], s["value"])
                                             if isinstance(v, (int, float))} for s in series["docs"]}


def fund_changes(vintages: dict, month: str) -> dict:
    """{(country, Y): projection of Y minus value of Y-1} in the April vintage of Y or the October one of Y-1."""
    out = {}
    for y in YEARS:
        values = vintages.get(f"{y if month == '04' else y - 1}-{month}", {})
        for c, v in values.items():
            if y in v and y - 1 in v:
                out[(c, y)] = v[y] - v[y - 1]
    return out


def annual_outcomes(panel: list, years=YEARS) -> dict:
    """{(country, Y): previous-year mean and change of the annual mean}, only with all eight quarters observed."""
    rate = {(r["country"], int(r["quarter"])): float(r["une15"]) for r in panel if r["une15"] not in ("", None)}
    out = {}
    for c in sorted({c for c, _ in rate}):
        for y in years:
            before = [rate.get((c, 4 * (y - 1) + i)) for i in range(4)]
            now = [rate.get((c, 4 * y + i)) for i in range(4)]
            if None not in before + now:
                out[(c, y)] = dict(previous_mean=sum(before) / 4, change=sum(now) / 4 - sum(before) / 4)
    return out


def model_changes(paths: dict, outcomes: dict) -> dict:
    """Mean of the four forecasts from origin Y-1 Q4 minus the observed annual mean of Y-1."""
    out = {}
    for (c, y), o in outcomes.items():
        path = paths.get((c, 4 * y - 1))
        if path is not None and all(math.isfinite(v) for v in path):
            out[(c, y)] = float(np.mean(path)) - o["previous_mean"]
    return out


def annual_errors(outcomes: dict, changes: dict) -> dict:
    """{forecaster: {(country, Y): absolute error}} on the economy-years every forecaster covers."""
    common = set(outcomes).intersection(*changes.values())
    return {m: {k: abs(v[k] - outcomes[k]["change"]) for k in sorted(common)} for m, v in changes.items()}


def e20() -> dict:
    manifest = json.loads((out_dir("e20") / "raw-manifest.json").read_text())
    vintages = {}
    for f in manifest["files"]:
        path = out_dir("e20") / f["file"]
        if H.sha256(path) != f["sha256"]:
            raise SystemExit(f"E20_RAW_CHANGED: {path}")
        vintages[f["vintage"]] = parse_vintage(json.loads(path.read_text()))
    outcomes = annual_outcomes(read_csv(H.PIPELINE / "panel.csv"))
    hybrid_paths, _ = T.npz_trajectories(T.heldout_files())
    comparators = T.comparator_paths(T.records())
    changes = {HYBRID: model_changes(hybrid_paths, outcomes)}
    for label, model in MODELS.items():
        if model in comparators:                                  # SARIMA forecasts one quarter only and is left out
            changes[label] = model_changes(comparators[model], outcomes)
    for label, month in FUND.items():
        changes[label] = {k: v for k, v in fund_changes(vintages, month).items() if k in outcomes}
    errors = annual_errors(outcomes, changes)
    keys, group_of = list(errors[HYBRID]), groups()

    def score(sub):
        return {m: dict(mae=float(np.mean([e[k] for k in sub])), economy_years=len(sub),
                        economies=len({k[0] for k in sub})) for m, e in errors.items()} if sub else {}

    paired = H.paired_module()
    contrasts = {}
    for label in FUND:
        diff = [(k, errors[HYBRID][k] - errors[label][k]) for k in keys]
        contrasts[label] = dict(difference=sum(v for _, v in diff) / len(diff), economy_years=len(diff),
                                economy_bootstrap=list(paired.boot(diff, lambda k: k[0])))
    summary = dict(
        target="change of the annual mean unemployment rate from Y-1 to Y (pp)", years=list(YEARS),
        source=dict(manifest="raw-manifest.json", vintages=list(vintages)),
        information_sets=["April of Y follows Y-1 Q4 and may use early news of Y (advantage of the Fund).",
                          "October of Y-1 precedes Y-1 Q4 (advantage of the hybrid).",
                          "The hybrid reads the frozen 2026 download, not first releases (advantage of the hybrid)."],
        economy_years=len(keys), economies=len({k[0] for k in keys}),
        excluded_economy_years={m: sorted(f"{c} {y}" for c, y in set(outcomes) - set(v)) for m, v in changes.items()},
        overall=score(keys), by_year={y: score([k for k in keys if k[1] == y]) for y in YEARS},
        by_group={g: score([k for k in keys if group_of[k[0]] == g]) for g in H.GROUPS},
        paired_hybrid_minus_fund=contrasts)
    cuts = [("Overall", summary["overall"])] + [(str(y), v) for y, v in summary["by_year"].items()] + \
           [(g, v) for g, v in summary["by_group"].items()]
    md = ["### E20, OF1. Mean absolute error of the annual change (pp), common economy-years", "",
          " ".join(summary["information_sets"]), "",
          H.table(["Cut", "Forecaster", "MAE", "Economy-years", "Economies"],
                  [[cut, m, num(v["mae"]), v["economy_years"], v["economies"]]
                   for cut, s in cuts for m, v in s.items()])]
    of2 = ["### E20, OF2. Hybrid minus Fund, absolute error (negative favours the hybrid)", "",
           "Two-sided 95% economy bootstrap, 2,000 draws, seed 0. It decides nothing; no bootstrap over three years.", "",
           H.table(["Vintage", "Difference", "Economy bootstrap", "Economy-years"],
                   [[m, f"{v['difference']:+.3f}",
                     f"[{v['economy_bootstrap'][0]:+.3f}, {v['economy_bootstrap'][1]:+.3f}]", v["economy_years"]]
                    for m, v in contrasts.items()])]
    write_report("e20", summary, {"e20-mae.md": "\n".join(md), "e20-paired.md": "\n".join(of2)})
    return summary


def main(argv=None):
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    a = argparse.ArgumentParser(prog="Unemployment_Forecast.readings",
                                description="E18-E20 of protocol v14, exploratory readings")
    a.add_argument("command", choices=("e18", "e19-control", "e19-folds", "e19", "e20-fetch", "e20"),
                   help="e18: errors by economy and in persons; e19-control: refit folds 2012-2022 and compare; e19-folds: "
                        "fit folds 2008-2011; e19: errors by episode; e20-fetch: download the WEO vintages; "
                        "e20: annual changes beside the Fund")
    a.add_argument("--fold", type=int, action="append", choices=NEW_FOLDS, help="e19-folds: folds to fit")
    a.add_argument("--jobs", type=int, help="e19-folds and e19-control: parallel one-thread processes (default 4 and 6)")
    o = a.parse_args(argv)
    if o.command == "e19-folds":
        for m in run_folds(tuple(o.fold or NEW_FOLDS), o.jobs or len(NEW_FOLDS)):
            print(m["fold"], m["seconds"], "s", len(m["evaluated_economies"]), "economies")
    elif o.command == "e19-control":
        print(json.dumps(control(o.jobs or 6)["read_from_refit"], indent=1))
    else:
        {"e18": e18, "e19": e19, "e20-fetch": fetch, "e20": e20}[o.command]()
        print(o.command, "written")


if __name__ == "__main__":
    main()
