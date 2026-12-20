"""E16 of experiments protocol v11: exploratory whole-trajectory readings of the held-out forecasts (TR1-TR4).

A trajectory is the four forecasts h = 1..4 that one fitted model issues from one origin: the fold model whose year
holds the origin's first target (operator, 2026-12-19, "dale A"). The held-out hybrid trajectories are read from the
stored unrounded forecasts of the held-out run (`Results/runs/<Y>/unrounded.npz`, every horizon of every evaluated
origin), so their h1 cell is the stored E10 cell. Two models have no stored all-horizon output and are refitted under
the reproduction rule (a refit is admitted only when every target cell it shares with the stored files lies within
0.001 pp of them):

- the hybrid (data start only: no zero start, no Shapley, no factorial) on the development folds 2012-2022, which
  supply the TR4 scale and calibration trajectories (operator, 2026-12-19: "si, reentrena PSANH con la regla de
  reproduccion"); compared with `datasets/mixed-panel/Results/final/<Y>/predictions.csv`, model "final";
- the pooled LSTNet and the closed-form comparators on the held-out folds 2023-2025 (operator, 2026-12-19: "si,
  reentrena LSTNet con la regla de reproduccion"); compared with `Results/runs/<Y>/comparators.csv`.

Every model, fit and rule is the development pipeline, imported unchanged through `heldout.pipeline`. The
comparators' all-horizon outputs are exposed by `AllHorizons`, which changes no fitted parameter and restores every
patched name on exit.

Commands (target interpreter, from the repository root, with PYTHONPATH=src):
    python -m Unemployment_Forecast.trajectory refit-dev [--fold Y ...] [--jobs N]      hybrid, development folds
    python -m Unemployment_Forecast.trajectory refit-heldout [--fold Y ...] [--jobs N]  LSTNet and closed-form
    python -m Unemployment_Forecast.trajectory probe [--dev-fold 2016] [--heldout-fold 2023]
                                                                                       timing probe (scratch output)
    python -m Unemployment_Forecast.trajectory report                                  TR1-TR4 tables, rows, figures
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
import platform
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from Unemployment_Forecast import heldout as H
from Unemployment_Forecast.heldout import (EXAMPLES, FOLDS, PIPELINE, WINDOW, Recorder, bh, block_upper, boot_p,
                                           cluster_t, fmt, mase_scales, net_keys, paired_module, pipeline, table,
                                           unrounded, write_csv)

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v11.md",
    "sections": ["E16"],
    "experiments": ["E16"],
    "equations": ["10", "11"],
    "invariants": ["heldout_h1_equals_stored_cell", "one_fitted_model_per_trajectory",
                   "scale_and_quantile_sets_disjoint", "refit_outside_tolerance_not_admitted",
                   "scored_targets_inside_test_window", "simultaneous_band_covers_at_conformal_quantile"],
}

DEV_FOLDS = tuple(range(2012, 2023))
SCALE_FOLDS = (2012, 2016)          # fold years (inclusive) whose trajectories give the TR4 scale
CALIBRATION_FIRST = 2017            # calibration targets are dated from 2017 Q1 to the end of year Y - 1
ALPHA = 0.05                        # TR1/TR2 significance level
ALPHA_BAND = 0.10                   # TR3/TR4: 90% intervals and band
MIN_GROUP = 20                      # fewer calibration trajectories in a group: the pooled quantile
TOLERANCE = 0.001                   # reproduction rule, percentage points
H1_TOLERANCE = 1e-4                 # stored E10 cells are seed forecasts rounded to 4 decimals
COVERAGE_RANGE = (0.85, 0.95)
SEEDS = (801, 802, 803)
ARM = "LSTNet core + highway"
E16_GROUPS = ("Europe", "Balkans", "Latin America")
E16_GROUP = {"Europe": "Europe", "Balkans": "Balkans", "Pacific Alliance": "Latin America",
             "Other Latin America": "Latin America"}
LSTNET = "LSTNet (pooled)"
TR1 = (("lstnet", "Pooled LSTNet", LSTNET), ("local-linear", "Local linear", "local linear, per country"),
       ("ridge-country", "Ridge with country effects", "pooled ridge"),
       ("ridge-seasonal", "Ridge with country seasonal effects", "pooled ridge + country seasonal effects"),
       ("seasonal-naive", "Seasonal naive", "seasonal naive"), ("persistence", "Persistence", "persistence"))
TR2 = TR1[:4]
COMPARATORS = tuple(model for _, _, model in TR1)
CLOSED_FORM = tuple(model for model in COMPARATORS if model != LSTNET)
REFITS = (("dev", "Hybrid, development folds", DEV_FOLDS), ("lstnet", "Pooled LSTNet, held-out folds", FOLDS),
          ("closed", "Closed-form comparators", FOLDS))
TEST = "paired bootstrap, quarter and economy"
CORRECTION = "Benjamini–Hochberg (exploratory family)"
EXAMPLE_ORIGIN = 4 * 2023 + 3       # 2023 Q4, fixed before the run
EXCLUDED = "inconclusive (refit excluded by the reproduction rule)"


# ---------------------------------------------------------------- time, groups and places

def fold_of(origin: int) -> int:
    """The fold whose year holds the origin's first target (quarter index q = 4 * year + quarter - 1)."""
    return (origin + 1) // 4


def in_window(origin: int) -> bool:
    """All four targets of the origin lie in the v10 test window 2023 Q1 - 2025 Q4."""
    return WINDOW[0] <= origin + 1 and origin + 4 < WINDOW[1]


def quarter(q: int) -> str:
    return f"{q // 4}Q{q % 4 + 1}"


def group_of(country: str) -> str:
    if not H.GROUP_OF:
        H.load_groups()
    return E16_GROUP[H.GROUP_OF[country]]


def e16_dir() -> Path:
    return H.RESULTS / "e16"


def refit_dir(kind: str, year: int) -> Path:
    return e16_dir() / "refits" / kind / str(year)


def heldout_files() -> dict:
    return {y: H.RESULTS / "runs" / str(y) / "unrounded.npz" for y in FOLDS}


def hybrid_key(seed: int) -> str:
    return f"hybrid|{ARM}|data|{seed}"


# ---------------------------------------------------------------- trajectories

def npz_trajectories(files: dict, outcome_key: str = "__y__") -> tuple:
    """Seed-mean hybrid paths {(country, origin): [h1..h4]} of every origin whose first target lies in the file's fold
    year (one fitted model per trajectory), and the outcomes {(country, origin, h): y} the files hold."""
    paths, outcomes = {}, {}
    for year, f in sorted(files.items()):
        z = np.load(f)
        mean = np.mean([z[hybrid_key(s)] for s in SEEDS], 0)
        ys = z[outcome_key]
        for i, key in enumerate(z["__keys__"]):
            c, o = str(key).split("|")
            o = int(o)
            if fold_of(o) == year:
                paths[(c, o)] = mean[i].astype(np.float64)
            for j in range(4):
                if np.isfinite(ys[i, j]):
                    outcomes[(c, o, j + 1)] = float(ys[i, j])
    return paths, outcomes


def trajectories(paths: dict, outcomes: dict) -> list:
    """Trajectories with four forecasts and four observed outcomes."""
    out = []
    for (c, o), f in sorted(paths.items()):
        y = np.array([outcomes.get((c, o, h), np.nan) for h in (1, 2, 3, 4)])
        f = np.asarray(f, dtype=np.float64)
        if np.isfinite(f).all() and np.isfinite(y).all():
            out.append(dict(country=c, origin=o, fold=fold_of(o), group=group_of(c), f=f, y=y))
    return out


def scored(trajs: list) -> list:
    """The trajectories E16 scores: all four targets inside the test window."""
    return [t for t in trajs if in_window(t["origin"])]


def h1_deviation(paths: dict) -> tuple:
    """Largest |trajectory h1 - stored E10 cell| over every stored h1 cell (E10's seed-mean of predictions.csv), and
    the number of cells checked. A stored h1 cell without a trajectory is refused."""
    stored = H.forecasts("predictions.csv", "final")
    dev, n = 0.0, 0
    for (c, o, h), (f, _) in stored.items():
        if h != 1:
            continue
        if (c, o) not in paths:
            raise SystemExit(f"E16_H1_MISSING: stored E10 cell {c} {quarter(o + 1)} has no trajectory")
        dev = max(dev, abs(float(paths[(c, o)][0]) - f))
        n += 1
    return dev, n


# ---------------------------------------------------------------- reproduction rule

def compare_cells(ours: dict, stored: dict, tol: float = TOLERANCE) -> dict:
    """Every stored cell against the refit's own: admitted only when all are present and none differs by more than
    `tol` percentage points."""
    shared = [k for k in stored if k in ours]
    devs = [abs(ours[k] - stored[k]) for k in shared]
    largest = max((d if math.isfinite(d) else math.inf for d in devs), default=math.nan)
    missing = len(stored) - len(shared)
    return dict(shared_cells=len(shared), missing_cells=missing, largest_deviation=largest,
                admitted=bool(shared) and missing == 0 and largest <= tol)


class AllHorizons:
    """Exposes every horizon the comparators already compute, without changing a fitted parameter or a selection:

    - `seasonal.labels` returns, for the fold year only, evaluation labels widened to every built horizon of the same
      origins. `lstnet.evaluate` and `seasonal.evaluate` read those labels only to choose the evaluated origins (the
      same rows) and the cells they write; training, inner selection and lambda choice read the other labels.
    - `mixed.local_linear`'s output (every horizon of the evaluated origins) is kept.

    Restores both names on exit."""

    def __init__(self, ns, year: int):
        self.ns, self.year, self.local_linear = ns, year, []

    def __enter__(self):
        ns, cap = self.ns, self
        self._labels, self._local_linear = ns.sz.labels, ns.m.local_linear

        def labels(d, year):
            y_tr, y_ev = cap._labels(d, year)
            if year != cap.year:
                return y_tr, y_ev
            rows = (~np.isnan(y_ev)).any(1)
            return y_tr, np.where(rows[:, None], d["y"], np.nan)

        def local_linear(d, tr, ev):
            out = cap._local_linear(d, tr, ev)
            cap.local_linear.append((np.array(ev), np.array(out)))
            return out

        ns.sz.labels, ns.m.local_linear = labels, local_linear
        return self

    def __exit__(self, *exc):
        self.ns.sz.labels, self.ns.m.local_linear = self._labels, self._local_linear
        return False


def stamp() -> dict:
    return dict(git=H.git_state(), module=H.sha256(Path(__file__)),
                finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())


def staged(write):
    """Run a refit into a hidden sibling folder and move it into place only when it finishes, so a crashed refit
    leaves nothing behind and can be rerun."""
    def run(year: int, out: Path) -> dict:
        out = Path(out)
        if out.exists():
            raise SystemExit(f"E16_REFIT_EXISTS: {out}")
        tmp = out.parent / f".{out.name}.partial"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        try:
            rep = write(year, tmp)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        tmp.rename(out)
        return rep
    return run


def refit_dev(year: int, out: Path | None = None) -> dict:
    """The hybrid's data start on development fold `year`, by `final.train` (the path of `final.evaluate` and
    `heldout.run_fold`, at the held-out cutoff as the fold-2022 replay ran), stored unrounded for every horizon."""
    return staged(_refit_dev)(year, out if out is not None else refit_dir("dev", year))


def _refit_dev(year: int, out: Path) -> dict:
    t0 = time.time()
    ns = pipeline(WINDOW[1])
    assert ns.final.INIT is True, "the frozen hybrid's scored start is the data start"
    assert ns.final.ARM == ARM, f"the frozen hybrid's arm is {ns.final.ARM!r}, not {ARM!r}"
    d = ns.sz.prepare()
    s = ns.final.setup(d, year)
    with Recorder(ns, "hybrid") as rec:
        for seed in ns.m.SEEDS:
            ns.final.train(d, s, seed)
    preds = unrounded(ns, d, year, rec.nets, net_keys(rec.nets, "hybrid"))
    preds["__y_all__"] = d["y"][s["ev"]] + d["base"][s["ev"]][:, None]
    np.savez_compressed(out / "unrounded.npz", **preds)
    stored = {(int(r["seed"]), r["country"], int(r["origin"]), int(r["h"])): float(r["pred"])
              for r in csv.DictReader(open(PIPELINE / "Results" / "final" / str(year) / "predictions.csv"))
              if r["model"] == "final"}
    index = {str(k): i for i, k in enumerate(preds["__keys__"])}
    ours = {(seed, c, o, h): float(preds[hybrid_key(seed)][index[f"{c}|{o}"], h - 1])
            for (seed, c, o, h) in stored if f"{c}|{o}" in index}
    rep = dict(refit="dev", fold=year, cutoff=ns.m.CUTOFF, compared_with=f"datasets/mixed-panel/Results/final/{year}/"
               "predictions.csv, model final", models={"hybrid (data start)": compare_cells(ours, stored)},
               seconds=round(time.time() - t0, 1), **stamp())
    rep["admitted"] = all(v["admitted"] for v in rep["models"].values())
    (out / "reproduction.json").write_text(json.dumps(rep, indent=1) + "\n")
    return rep


def refit_heldout(year: int, out: Path | None = None) -> dict:
    """The pooled LSTNet and the closed-form comparators on held-out fold `year`, by `mixed.evaluate`,
    `seasonal.evaluate` and `lstnet.evaluate` called as `heldout.run_fold` calls them, with every horizon exposed."""
    return staged(_refit_heldout)(year, out if out is not None else refit_dir("heldout", year))


def _refit_heldout(year: int, out: Path) -> dict:
    t0 = time.time()
    ns = pipeline(WINDOW[1])
    d = ns.sz.prepare()
    panel = ns.m.load()
    dm = ns.m.samples(panel, ns.m.RATES + ns.m.STRUCTURE + ns.m.FLOWS)
    assert list(dm["keys"]) == list(d["keys"])
    with AllHorizons(ns, year) as cap:
        ns.m.evaluate(panel, dm, year, encoders=())
        arms, ns.sz.ARMS = ns.sz.ARMS, ()
        try:
            rows = ns.sz.evaluate(d, year)
        finally:
            ns.sz.ARMS = arms
        rows += ns.lstnet.evaluate(d, year)
    rows = [r for r in rows if r["model"] in COMPARATORS]
    (ev, ll), = cap.local_linear
    for i, k in enumerate(ev):
        c, o = dm["keys"][k]
        base = dm["base"][k]
        for j, h in enumerate(ns.m.H):
            y = dm["y"][k, j]
            for model, pred in (("persistence", 0.0), ("seasonal naive", d["snaive"][k, j]),
                                ("local linear, per country", ll[i, j])):
                if not np.isnan(pred):
                    rows.append(dict(fold=year, model=model, seed=0, country=c, group=ns.m.s.GROUP[c], origin=o, h=h,
                                     y=round(float(y + base), 4) if not np.isnan(y) else "",
                                     pred=round(float(pred + base), 4)))
    write_csv(out / "comparators.csv", rows)
    ours = {(r["model"], int(r["seed"]), r["country"], int(r["origin"]), int(r["h"])): float(r["pred"]) for r in rows}
    stored = defaultdict(dict)
    for r in csv.DictReader(open(H.RESULTS / "runs" / str(year) / "comparators.csv")):
        if r["model"] in COMPARATORS and r["pred"] != "":
            stored[r["model"]][(r["model"], int(r["seed"]), r["country"], int(r["origin"]), int(r["h"]))] = float(r["pred"])
    models = {model: compare_cells(ours, stored[model]) for model in COMPARATORS}
    rep = dict(refit="heldout", fold=year, cutoff=ns.m.CUTOFF, compared_with=f"Results/runs/{year}/comparators.csv",
               models=models, seconds=round(time.time() - t0, 1), **stamp())
    rep["admitted"] = all(v["admitted"] for v in models.values())
    (out / "reproduction.json").write_text(json.dumps(rep, indent=1) + "\n")
    return rep


def records() -> dict:
    """Reproduction records on disk: {"dev": {Y: record or None}, "heldout": {Y: record or None}}."""
    read = lambda f: json.loads(f.read_text()) if f.exists() else None
    return dict(dev={y: read(refit_dir("dev", y) / "reproduction.json") for y in DEV_FOLDS},
                heldout={y: read(refit_dir("heldout", y) / "reproduction.json") for y in FOLDS})


def refit_groups(recs: dict) -> dict:
    """Per refit of the protocol's table: folds on disk, shared cells, largest deviation, admitted folds."""
    out = {}
    for name, label, folds in REFITS:
        kind, models = ("dev", None) if name == "dev" else ("heldout", (LSTNET,) if name == "lstnet" else CLOSED_FORM)
        per = {}
        for y in folds:
            r = recs[kind][y]
            if r is None:
                continue
            ms = [v for m_, v in r["models"].items() if models is None or m_ in models]
            per[y] = dict(shared=sum(v["shared_cells"] for v in ms), largest=max(v["largest_deviation"] for v in ms),
                          admitted=all(v["admitted"] for v in ms),
                          models={m_: v["admitted"] for m_, v in r["models"].items() if models is None or m_ in models})
        out[name] = dict(label=label, folds=list(folds), present=sorted(per), per_fold=per,
                         shared_cells=sum(v["shared"] for v in per.values()),
                         largest_deviation=max((v["largest"] for v in per.values()), default=math.nan),
                         admitted=len(per) == len(folds) and all(v["admitted"] for v in per.values()),
                         excluded=[y for y, v in per.items() if not v["admitted"]])
    return out


def reproduction_table(recs: dict | None = None) -> str:
    """Writes the protocol's Refit | Folds | Shared cells | Largest deviation | Admitted table from the records."""
    groups = refit_groups(recs or records())
    rows, md_rows = [], []
    for name, g in groups.items():
        folds = f"{len(g['present'])} of {len(g['folds'])}"
        adm = ("yes" if g["admitted"] else "no" if g["excluded"] else "owed") + \
              (f" (excluded: {', '.join(map(str, g['excluded']))})" if g["excluded"] else "")
        rows.append(dict(refit=g["label"], folds=folds, shared_cells=g["shared_cells"],
                         largest_deviation=g["largest_deviation"], admitted=adm))
        md_rows.append([g["label"], folds, g["shared_cells"],
                        "" if math.isnan(g["largest_deviation"]) else f"{g['largest_deviation']:.6f}", adm])
    tables = e16_dir() / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    write_csv(tables / "e16-refits.csv", rows)
    md = ("### E16. Refits under the reproduction rule (admitted within 0.001 pp of every shared stored cell)\n\n" +
          table(["Refit", "Folds", "Shared cells", "Largest deviation", "Admitted"], md_rows))
    (tables / "e16-refits.md").write_text(md)
    return md


def require_refits(recs: dict) -> None:
    missing = [f"dev {y}" for y, r in recs["dev"].items() if r is None] + \
              [f"held-out {y}" for y, r in recs["heldout"].items() if r is None]
    if missing:
        raise SystemExit("E16_REFITS_MISSING: no reproduction record for " + ", ".join(missing) +
                         "; run `python -m Unemployment_Forecast.trajectory refit-dev` and `refit-heldout` first")


def comparator_paths(recs: dict) -> dict:
    """{model: {(country, origin): seed-mean path}} from the admitted held-out refits, one fold model per origin."""
    out = {m_: {} for m_ in COMPARATORS}
    for y in FOLDS:
        r = recs["heldout"][y]
        if r is None:
            continue
        acc = defaultdict(lambda: defaultdict(list))
        for row in csv.DictReader(open(refit_dir("heldout", y) / "comparators.csv")):
            o = int(row["origin"])
            if row["model"] in COMPARATORS and row["pred"] != "" and fold_of(o) == y and r["models"][row["model"]]["admitted"]:
                acc[(row["model"], row["country"], o)][int(row["h"])].append(float(row["pred"]))
        for (m_, c, o), by_h in acc.items():
            out[m_][(c, o)] = np.array([np.mean(by_h[h]) if by_h.get(h) else np.nan for h in (1, 2, 3, 4)])
    return out


# ---------------------------------------------------------------- TR1 and TR2: path accuracy and shape

def path_mae(f, y) -> float:
    return float(np.mean(np.abs(np.asarray(f) - np.asarray(y))))


def increment_mae(f, y) -> float:
    """Absolute error of the forecast change from h-1 to h against the observed one, h = 2..4."""
    return float(np.mean(np.abs(np.diff(np.asarray(f)) - np.diff(np.asarray(y)))))


def aspa(cells, block: int = 4, draws: int = 2000, seed: int = 0) -> tuple:
    """Complement after Quaedvlieg (2021), average SPA with equal weights over h: the per-trajectory loss differential
    (comparator minus hybrid, so a positive mean favours the hybrid), averaged per origin quarter over economies, its
    mean studentized by a moving-block bootstrap over origin quarters (block = 4, the overlap of the trajectories);
    one-sided p of H0: mean <= 0. Its critical values rest on time asymptotics about twelve quarters do not reach;
    it decides nothing."""
    by = defaultdict(list)
    for (_, o), v in cells:
        by[o].append(-v)
    x = np.array([np.mean(by[q]) for q in sorted(by)])
    T = len(x)
    if T < 2:
        return math.nan, math.nan, T
    b = min(block, T)
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    for i in range(draws):
        idx = np.concatenate([np.arange(s, s + b) for s in rng.integers(0, T - b + 1, math.ceil(T / b))])[:T]
        means[i] = x[idx].mean()
    zeta = means.std(ddof=1)
    if zeta == 0:
        return math.nan, math.nan, T
    stat = x.mean() / zeta
    p = (int(((means - x.mean()) / zeta >= stat).sum()) + 1) / (draws + 1)
    return float(stat), float(p), T


def path_contrast(paired, hyb: list, cmp: dict, loss, scales: dict | None = None) -> dict:
    """Paired per-trajectory difference (hybrid minus comparator) of `loss`, with the quarter and the economy bootstrap
    of the validation scheme (2,000 draws, generator seed 0 per contrast, origin quarters and economies resampled)."""
    cells, mase, la, lb = [], [], [], []
    for t in hyb:
        f = cmp.get((t["country"], t["origin"]))
        if f is None or not np.isfinite(f).all():
            continue
        a, b = loss(t["f"], t["y"]), loss(f, t["y"])
        cells.append(((t["country"], t["origin"]), a - b))
        la.append(a)
        lb.append(b)
        if scales is not None:
            mase.append((a - b) / scales[t["country"]])
    if not cells:
        return None
    q, e = paired.draws(cells, lambda k: k[1]), paired.draws(cells, lambda k: k[0])
    mean = sum(v for _, v in cells) / len(cells)
    t_stat, t_p, _ = cluster_t(cells) if len({c for (c, _), _ in cells}) > 1 else (math.nan, math.nan, 1)
    s_stat, s_p, s_T = aspa(cells)
    return dict(n=len(cells), mean=mean, mase_mean=float(np.mean(mase)) if mase else None,
                quarter_upper=q[1899], economy_upper=e[1899], quarter_p=boot_p(q), economy_p=boot_p(e),
                mae_ratio=float(np.mean(la) / np.mean(lb)) if np.mean(lb) else math.nan,
                economies=len({c for (c, _), _ in cells}), quarters=len({o for (_, o), _ in cells}),
                panel_t=t_stat, panel_p=t_p, block_upper=block_upper(cells, 4),
                aspa_statistic=s_stat, aspa_p=s_p, aspa_quarters=s_T)


def contrast_verdict(r: dict | None, adj_q: float | None, adj_e: float | None, excluded: bool) -> str:
    """v10 matrix for TR1/TR2: supported (adjusted p < 0.05 under both bootstraps), not supported (mean difference at
    or above zero), partially supported (under one), inconclusive otherwise or when a refit is excluded."""
    if excluded or r is None:
        return EXCLUDED if excluded else "inconclusive"
    if adj_q < ALPHA and adj_e < ALPHA:
        return "supported"
    if r["mean"] >= 0:
        return "not_supported"
    if adj_q < ALPHA or adj_e < ALPHA:
        return "partially_supported"
    return "inconclusive"


# ---------------------------------------------------------------- TR3 and TR4: joint coverage

def conformal_quantile(scores, alpha: float) -> float:
    """Split-conformal (1 - alpha) quantile: the ceil((n + 1)(1 - alpha))-th smallest score, unbounded (inf) when
    that rank exceeds n (Bonferroni at alpha/4 under 39 calibration trajectories). A 1e-9 guard keeps an exact
    integer product from rounding up."""
    v = sorted(scores)
    k = math.ceil((len(v) + 1) * (1 - alpha) - 1e-9)
    return math.inf if not v or k > len(v) else float(v[k - 1])


def scale_set(pool: list) -> list:
    return [t for t in pool if SCALE_FOLDS[0] <= t["fold"] <= SCALE_FOLDS[1]]


def calibration_set(pool: list, year: int) -> list:
    """Trajectories whose four targets are dated from 2017 Q1 to the end of year - 1, pandemic quarters included."""
    return [t for t in pool if 4 * CALIBRATION_FIRST <= t["origin"] + 1 and t["origin"] + 4 <= 4 * year - 1]


def tr4_scale(pool: list) -> dict:
    """Per group and horizon: the MAE on the trajectories of development folds 2012-2016."""
    out = {}
    for g in E16_GROUPS:
        e = np.array([np.abs(t["f"] - t["y"]) for t in scale_set(pool) if t["group"] == g])
        out[g] = e.mean(0) if len(e) else np.full(4, np.nan)
    return out


def score(t: dict, scale: dict) -> float:
    """Rectangular scaled nonconformity score: the largest over h of |error| / scale(h, group)."""
    return float(np.max(np.abs(t["f"] - t["y"]) / scale[t["group"]]))


def band(t: dict, q: float, scale: dict) -> tuple:
    w = q * scale[t["group"]]
    return t["f"] - w, t["f"] + w


def covers(t: dict, lo, hi) -> bool:
    return bool(np.all((np.asarray(lo) <= t["y"]) & (t["y"] <= np.asarray(hi))))


def quantiles(calib: list, scale: dict, alpha: float = ALPHA_BAND) -> dict:
    """Per group: the simultaneous-band quantile (pooled when the group has fewer than 20 calibration trajectories)
    and the Bonferroni per-horizon quantiles at alpha/4 (unbounded under 39)."""
    pooled = conformal_quantile([score(t, scale) for t in calib], alpha)
    out = {}
    for g in E16_GROUPS:
        mine = [t for t in calib if t["group"] == g]
        own = conformal_quantile([score(t, scale) for t in mine], alpha)
        bonf = [conformal_quantile([abs(t["f"][j] - t["y"][j]) for t in mine], alpha / 4) for j in range(4)]
        out[g] = dict(n=len(mine), q=own if len(mine) >= MIN_GROUP else pooled, pooled=len(mine) < MIN_GROUP,
                      bonferroni=bonf)
    return out


def coverage_interval(paired, hits: list) -> tuple:
    """Share covered with its economy-bootstrap 95% interval (2,000 draws, generator seed 0)."""
    if not hits:
        return math.nan, math.nan, math.nan
    d = paired.draws(hits, lambda k: k[0])
    return sum(v for _, v in hits) / len(hits), d[50], d[1949]


def per_horizon_intervals() -> dict:
    """The 90% intervals of Ec. 10 as E11 built them, centred on the stored E10 cell of each target's fold (conformal, by horizon and group; every earlier fold calibrates),
    {(country, origin, h): (low, high, outcome)} on the held-out folds."""
    if str(PIPELINE) not in sys.path:
        sys.path.insert(0, str(PIPELINE))
    import uncertainty as u
    rows = u.load_rows(str(PIPELINE / "Results" / "final"), str(H.RESULTS / "runs"))
    pairs = u.intervals(rows, FOLDS)["conformal, by horizon and group"]
    return {(r["country"], int(r["origin"]), int(r["h"])): (lo, hi, r["y"]) for r, (lo, hi) in pairs if r["fold"] in FOLDS}


def tr3_cells(t: dict, iv: dict, centred: bool = True):
    """The per-horizon intervals of a trajectory: E11's half-width for each horizon and group, centred on the
    trajectory's own forecast (v11, the centre TR4 uses), or as E11 built them (`centred=False`)."""
    cells = [iv.get((t["country"], t["origin"], h)) for h in (1, 2, 3, 4)]
    if any(c is None for c in cells):
        return None
    if not centred:
        return [(lo, hi) for lo, hi, _ in cells]
    return [(f - (hi - lo) / 2, f + (hi - lo) / 2) for f, (lo, hi, _) in zip(t["f"], cells)]


def tr3_hit(t: dict, iv: dict, centred: bool = True):
    cells = tr3_cells(t, iv, centred)
    if cells is None:
        return None
    return bool(all(lo <= y <= hi for (lo, hi), y in zip(cells, t["y"])))


def tr3_verdict(low: float, high: float) -> str:
    if high < 0.90:
        return "supported"
    if low >= 0.90:
        return "not_supported"
    return "inconclusive"


def tr4_group_status(low: float, high: float) -> str:
    """A group's coverage interval wholly inside the range, wholly outside it, or spanning one of its ends."""
    a, b = COVERAGE_RANGE
    if a <= low and high <= b:
        return "inside"
    if high < a or low > b:
        return "outside"
    return "undecided"


def tr4_verdict(statuses: list, excluded: bool) -> str:
    """v11 hypothesis matrix: three groups inside supported, two partially supported, one or none not supported;
    an excluded refit is inconclusive, and so is a group interval that spans the range when reading it inside or
    outside would change the verdict."""
    if excluded:
        return EXCLUDED

    def by_count(inside: int) -> str:
        return "supported" if inside == 3 else "partially_supported" if inside == 2 else "not_supported"

    sure = sum(s == "inside" for s in statuses)
    low, high = by_count(sure), by_count(sure + sum(s == "undecided" for s in statuses))
    return low if low == high else "inconclusive"


def discussion_verdict(verdict: str) -> str:
    """The discussion file's verdict vocabulary: an excluded refit reads inconclusive."""
    return "inconclusive" if verdict == EXCLUDED else verdict


# ---------------------------------------------------------------- report

def report() -> dict:
    """TR1-TR4 from the stored held-out run and the refits on disk; refuses while a refit has no record, and reads a
    refit the reproduction rule excluded as inconclusive."""
    recs = records()
    require_refits(recs)
    H.load_groups()
    paired = paired_module()
    groups = refit_groups(recs)
    hyb_paths, outcomes = npz_trajectories(heldout_files())
    h1_dev, h1_n = h1_deviation(hyb_paths)
    if h1_dev > H1_TOLERANCE:
        raise SystemExit(f"E16_H1_MISMATCH: trajectory h1 differs from the stored E10 cell by {h1_dev:.2e} pp")
    test = scored(trajectories(hyb_paths, outcomes))
    comp = comparator_paths(recs)
    scales = mase_scales()
    excluded_model = {m_: any(not recs["heldout"][y]["models"][m_]["admitted"] for y in FOLDS) for m_ in COMPARATORS}

    res, ps = {}, {}
    for hyp, specs, loss in (("TR1", TR1, path_mae), ("TR2", TR2, increment_mae)):
        for slug, label, model in specs:
            name = f"E16-{hyp}-{slug}"
            r = None if excluded_model[model] else path_contrast(paired, test, comp[model], loss,
                                                                  scales if hyp == "TR1" else None)
            res[name] = dict(hypothesis=hyp, label=label, model=model, result=r, excluded=excluded_model[model])
            if r is not None:
                ps[(name, "quarter")], ps[(name, "economy")] = r["quarter_p"], r["economy_p"]
    adj = bh(ps) if ps else {}
    sig, lines, sig_lines, csv_rows = [], [], [], []
    for name, v in res.items():
        r = v["result"]
        aq, ae = adj.get((name, "quarter")), adj.get((name, "economy"))
        v["verdict"] = contrast_verdict(r, aq, ae, v["excluded"])
        v["p_adjusted"] = dict(quarter=aq, economy=ae)
        metric = "path MAE" if v["hypothesis"] == "TR1" else "increment MAE"
        row = dict(comparison=name, test=TEST, statistic=None, p_value=None, p_adjusted=None, correction=CORRECTION,
                   effect_size=None, effect_size_name=f"mean {metric} difference (pp), hybrid minus comparator, with "
                   f"the ratio of {metric}s beside it", ci_low=None, ci_high=None, n=None, alpha=ALPHA,
                   hypothesis=v["hypothesis"], experiment="E16", protocol_row=f"{v['hypothesis']} {v['label']}",
                   verdict=v["verdict"])
        if r is not None:
            row.update(statistic=round(r["mean"], 4), p_value=round(max(r["quarter_p"], r["economy_p"]), 4),
                       p_adjusted=round(max(aq, ae), 4), effect_size=round(r["mean"], 4), mae_ratio=round(r["mae_ratio"], 4),
                       ci_high=round(max(r["quarter_upper"], r["economy_upper"]), 4), n=r["n"],
                       quarter_p=round(r["quarter_p"], 4), economy_p=round(r["economy_p"], 4),
                       quarter_p_adjusted=round(aq, 4), economy_p_adjusted=round(ae, 4),
                       quarter_upper=round(r["quarter_upper"], 4), economy_upper=round(r["economy_upper"], 4),
                       mase_difference=None if r["mase_mean"] is None else round(r["mase_mean"], 4),
                       aspa_statistic=None if math.isnan(r["aspa_statistic"]) else round(r["aspa_statistic"], 4),
                       aspa_p=None if math.isnan(r["aspa_p"]) else round(r["aspa_p"], 4),
                       economies=r["economies"], quarters=r["quarters"],
                       reading="p_value and p_adjusted are the larger of the quarter and the economy bootstrap values "
                               "(the criterion needs both); ci_high is the larger one-sided upper 95% bound")
        sig.append(row)
        lines.append([f"{v['hypothesis']} {v['label']}", r["n"] if r else "", fmt(r["mean"]) if r else "",
                      fmt(r["quarter_upper"]) if r else "", fmt(r["economy_upper"]) if r else "",
                      fmt(r["mase_mean"]) if r and r["mase_mean"] is not None else "",
                      f"{aq:.3f} / {ae:.3f}" if r else "", v["verdict"]])
        sig_lines.append([name, TEST, fmt(r["mean"]) if r else "",
                          f"{r['quarter_p']:.4f} / {r['economy_p']:.4f}" if r else "",
                          f"{aq:.4f} / {ae:.4f}" if r else "", CORRECTION,
                          f"{r['mean']:+.3f} (ratio {r['mae_ratio']:.3f})" if r else "",
                          f"upper {r['quarter_upper']:+.3f} / {r['economy_upper']:+.3f}" if r else "",
                          r["n"] if r else "", ALPHA])
        csv_rows.append(dict(contrast=f"{v['hypothesis']} {v['label']}", trajectories=r["n"] if r else None,
                             mean_difference=r["mean"] if r else None, quarter_upper=r["quarter_upper"] if r else None,
                             economy_upper=r["economy_upper"] if r else None,
                             mase_difference=r["mase_mean"] if r else None, quarter_p_adjusted=aq,
                             economy_p_adjusted=ae, verdict=v["verdict"]))

    # TR3 and TR4
    dev_files = {y: refit_dir("dev", y) / "unrounded.npz" for y in DEV_FOLDS if recs["dev"][y]["admitted"]}
    dev_paths, dev_out = npz_trajectories(dev_files, "__y_all__")
    pool = trajectories({**dev_paths, **hyb_paths}, {**dev_out, **outcomes})
    scale = tr4_scale(pool)
    tr4_excluded = not groups["dev"]["admitted"]
    iv = per_horizon_intervals()
    qs = {y: quantiles(calibration_set(pool, y), scale) for y in FOLDS}
    per = {g: dict(tr3=[], tr3b=[], sim=[], bonf=[], w_sim=[], w_iv=[], w_bonf=[], econ=set()) for g in E16_GROUPS}
    bands = {}
    for t in test:
        g, key = t["group"], (t["country"], t["origin"])
        qy = qs[t["fold"]][g]
        lo, hi = band(t, qy["q"], scale)
        b = np.array(qy["bonferroni"])
        bands[key] = dict(simultaneous=(lo, hi), bonferroni=(t["f"] - b, t["f"] + b))
        per[g]["econ"].add(t["country"])
        hit, built = tr3_hit(t, iv), tr3_hit(t, iv, centred=False)
        if hit is not None:
            per[g]["tr3"].append((key, float(hit)))
            per[g]["tr3b"].append((key, float(built)))
            per[g]["w_iv"].append([iv[(*key, h)][1] - iv[(*key, h)][0] for h in (1, 2, 3, 4)])
        per[g]["sim"].append((key, float(covers(t, lo, hi))))
        per[g]["bonf"].append((key, float(covers(t, t["f"] - b, t["f"] + b))))
        per[g]["w_sim"].append(list(hi - lo))
        per[g]["w_bonf"].append(list(2 * b))
    tr34, glines, gcsv = {}, [], []
    for g in E16_GROUPS:
        p = per[g]
        c3, c3b, c4, cb = (coverage_interval(paired, p[k]) for k in ("tr3", "tr3b", "sim", "bonf"))
        st4 = tr4_group_status(c4[1], c4[2])
        ws = np.mean(p["w_sim"], 0) if p["w_sim"] else np.full(4, np.nan)
        calib = {y: qs[y][g]["n"] for y in FOLDS}
        tr34[g] = dict(economies=len(p["econ"]), trajectories=len(p["sim"]), calibration=calib, pooled_quantile={y: qs[y][g]["pooled"] for y in FOLDS},
                       quantile={y: qs[y][g]["q"] for y in FOLDS},
                       bonferroni_unbounded={y: any(math.isinf(x) for x in qs[y][g]["bonferroni"]) for y in FOLDS},
                       tr3=dict(coverage=c3[0], low=c3[1], high=c3[2], n=len(p["tr3"]), verdict=tr3_verdict(c3[1], c3[2]),
                                width_by_h=(np.mean(p["w_iv"], 0).tolist() if p["w_iv"] else None),
                                centre="the trajectory's own forecast"),
                       tr3_as_built=dict(coverage=c3b[0], low=c3b[1], high=c3b[2], n=len(p["tr3b"]),
                                         centre="the stored E10 cell of each target's fold", verdict=None),
                       tr4=dict(coverage=c4[0], low=c4[1], high=c4[2], width_by_h=ws.tolist(), status=st4,
                                inside=st4 == "inside"),
                       bonferroni=dict(coverage=cb[0], low=cb[1], high=cb[2],
                                       width_by_h=np.mean(p["w_bonf"], 0).tolist() if p["w_bonf"] else None))
        unb = [y for y, x in tr34[g]["bonferroni_unbounded"].items() if x]
        glines.append([g, len(p["econ"]), len(p["sim"]), " / ".join(f"{calib[y]}" for y in FOLDS),
                       f"{c3[0]:.3f} [{c3[1]:.3f}, {c3[2]:.3f}]", f"{c3b[0]:.3f} [{c3b[1]:.3f}, {c3b[2]:.3f}]",
                       f"{c4[0]:.3f} [{c4[1]:.3f}, {c4[2]:.3f}]",
                       f"{cb[0]:.3f}" + (f" (unbounded in {', '.join(map(str, unb))})" if unb else ""),
                       f"{ws[0]:.3f}", f"{ws[3]:.3f}",
                       f"TR3 {tr34[g]['tr3']['verdict']}; TR4 {st4}"])
        gcsv.append(dict(group=g, economies=len(p["econ"]), trajectories=len(p["sim"]), **{f"calibration_{y}": calib[y] for y in FOLDS},
                         tr3_coverage=c3[0], tr3_low=c3[1], tr3_high=c3[2], tr3_as_built_coverage=c3b[0],
                         tr3_as_built_low=c3b[1], tr3_as_built_high=c3b[2], tr4_coverage=c4[0], tr4_low=c4[1],
                         tr4_high=c4[2], bonferroni_coverage=cb[0], bonferroni_unbounded_folds=" ".join(map(str, unb)),
                         width_h1=ws[0], width_h4=ws[3], tr3_verdict=tr34[g]["tr3"]["verdict"],
                         tr4_status=st4))
    tr4 = tr4_verdict([v["tr4"]["status"] for v in tr34.values()], tr4_excluded)

    tables = e16_dir() / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    md1 = ("### E16. TR1 and TR2, hybrid minus comparator per trajectory (pp), held-out trajectories 2023 Q1-2025 Q4\n\n" +
           table(["Contrast", "Trajectories", "Mean path MAE difference", "Quarter bootstrap upper bound",
                  "Economy bootstrap upper bound", "Mean path MASE difference", "Adjusted p", "Verdict"], lines) +
           "\nAdjusted p: Benjamini-Hochberg over the E16 family, quarter / economy bootstrap. TR2 rows read the "
           "increment MAE.\n")
    md2 = ("### E16. TR3 and TR4, joint coverage of whole trajectories by group (90%, economy-bootstrap 95% intervals)\n\n" +
           table(["Group", "Economies", "Trajectories", "Calibration trajectories", "Joint coverage, per-horizon intervals",
                  "Joint coverage, per-horizon intervals as built", "Joint coverage, simultaneous band", "Joint coverage, Bonferroni band", "Width h1", "Width h4",
                  "Verdict"], glines) + f"\nCalibration trajectories per held-out fold {' / '.join(map(str, FOLDS))}; "
           f"widths are the simultaneous band's. Per-horizon intervals: E11's half-widths centred on the trajectory's "
           f"own forecast; as built: centred on the stored E10 cell of each target's fold (no verdict). An economy "
           f"bootstrap over few economies resamples few distinct sets. TR4 verdict: **{tr4}**.\n")
    md4 = ("### E16. Significance rows (exploratory)\n\n" +
           table(["Comparison", "Test", "Statistic", "Raw p", "Adjusted p", "Correction", "Effect size", "Interval", "n",
                  "alpha"], sig_lines))
    (tables / "e16-contrasts.md").write_text(md1)
    write_csv(tables / "e16-contrasts.csv", csv_rows)
    (tables / "e16-coverage.md").write_text(md2)
    write_csv(tables / "e16-coverage.csv", gcsv)
    (tables / "e16-significance.md").write_text(md4)
    write_csv(tables / "e16-significance.csv", [{k: v for k, v in r.items() if k != "reading"} for r in sig])
    reproduction_table(recs)
    for hyp, key, check, name in (("TR3", "tr3", "deterministic joint coverage, upper bound below 0.90",
                                  "joint coverage of the per-horizon 90% intervals centred on the trajectory"),
                                 ("TR4", "tr4", "deterministic coverage range check [0.85, 0.95]",
                                  "joint coverage of the 90% simultaneous band")):
        for g in E16_GROUPS:
            v = tr34[g][key]
            sig.append(dict(comparison=f"E16-{hyp}-coverage-{g.lower().replace(' ', '-')}",
                            test=f"{check}, economy-bootstrap 95% interval (2,000 draws, seed 0)",
                            statistic=round(v["coverage"], 4), p_value=None, p_adjusted=None,
                            correction="none (deterministic)", effect_size=round(v["coverage"], 4),
                            effect_size_name=name, ci_low=round(v["low"], 4), ci_high=round(v["high"], 4),
                            n=tr34[g]["trajectories"], alpha=None, hypothesis=hyp, experiment="E16",
                            economies=tr34[g]["economies"],
                            verdict=v["verdict"] if hyp == "TR3" else v["status"]))
    (H.RESULTS / "significance-e16.json").write_text(json.dumps(sig, indent=1) + "\n")
    examples = illustrative(test, hyb_paths, comp, bands, iv)
    summary = dict(stage="full", experiment="E16", exploratory=True,
                   protocol="experiments-retrospective-unemployment-forecasting-and-selective-shapley-v11.md",
                   window=["2023Q1", "2025Q4"], trajectories=len(test), h1_check=dict(largest_deviation=h1_dev, cells=h1_n),
                   verdicts=dict(**{k: discussion_verdict(v["verdict"]) for k, v in res.items()},
                                 **{f"TR3-{g.lower().replace(' ', '-')}": tr34[g]["tr3"]["verdict"] for g in E16_GROUPS},
                                 TR4=discussion_verdict(tr4)),
                   verdict_reasons={k: v["verdict"] for k, v in res.items() if v["verdict"] == EXCLUDED},
                   contrasts={k: dict(hypothesis=v["hypothesis"], model=v["model"], excluded=v["excluded"],
                                      p_adjusted=v["p_adjusted"], **(v["result"] or {})) for k, v in res.items()},
                   groups=tr34, scale={g: scale[g].tolist() for g in E16_GROUPS}, refits=groups, examples=examples,
                   readings=dict(coverage_interval="two-sided 95% economy bootstrap (draws 50 and 1949 of 2,000)",
                                 contrast_p="one-sided bootstrap p per unit, BH over the 20 unit p-values of the family",
                                 tr3_intervals="E11's half-widths by horizon and group centred on the trajectory's "
                                 "own forecast (v11); the intervals as built are reported beside it, no verdict",
                                 tr4_status="inside / outside when the group's economy-bootstrap interval lies wholly "
                                 "inside / outside [0.85, 0.95], undecided when it spans an end (inconclusive)",
                                 scale_set=f"trajectories of fold models {SCALE_FOLDS[0]}-{SCALE_FOLDS[1]}"))
    (e16_dir() / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    figures(examples, tr34)
    return dict(summary["verdicts"], **{k: v for k, v in summary["verdict_reasons"].items()})


def illustrative(test, hyb_paths, comp, bands, iv) -> dict:
    """Item (c): the four E10 example economies from origin 2023 Q4: observed path, hybrid, pooled LSTNet and local
    linear over h = 1..4, the TR4 simultaneous band and the per-horizon intervals of Ec. 10."""
    panel = defaultdict(dict)
    for r in csv.DictReader(open(PIPELINE / "panel.csv")):
        if r["une15"] != "":
            panel[r["country"]][int(r["quarter"])] = float(r["une15"])
    by = {(t["country"], t["origin"]): t for t in test}
    out, o = {}, EXAMPLE_ORIGIN
    for g, c in EXAMPLES.items():
        t = by.get((c, o))
        if t is None:
            continue
        lst, ll = comp[LSTNET].get((c, o)), comp["local linear, per country"].get((c, o))
        lo, hi = bands[(c, o)]["simultaneous"]
        cells = tr3_cells(t, iv)
        out[c] = dict(group=g, e16_group=t["group"], origin=quarter(o), t_input=[q / 4 for q in range(o - 7, o + 1)],
                      y_input=[panel[c].get(q) for q in range(o - 7, o + 1)], t_output=[(o + h) / 4 for h in (1, 2, 3, 4)],
                      target=t["y"].tolist(),
                      predictions={"Hybrid": t["f"].tolist(), "Pooled LSTNet": None if lst is None else lst.tolist(),
                                   "Local linear": None if ll is None else ll.tolist()},
                      bands={"Hybrid simultaneous band": [lo.tolist(), hi.tolist()],
                             "Per-horizon intervals (Ec. 10)": None if cells is None else
                             [[float(x[0]) for x in cells], [float(x[1]) for x in cells]]},
                      band_methods={"Hybrid simultaneous band": "TR4: split-conformal 90% quantile of the max-normalized "
                                    "score by group, calibration 2017 to the year before the fold",
                                    "Per-horizon intervals (Ec. 10)": "E11: conformal by horizon and group, 90%, "
                                    "half-width centred on the trajectory's forecast (v11 TR3)"})
    ill = H.RESULTS / "illustrative"
    ill.mkdir(parents=True, exist_ok=True)
    (ill / "e16-trajectories.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def figures(examples: dict, tr34: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from Unemployment_Forecast_Benchmark.ps_figures import apply_style, forecast_plot, grouped_bars, save_figure
    fig_dir, ill = H.RESULTS / "figures", H.RESULTS / "illustrative"   # the paths v11 declares, as E10 writes them
    fig_dir.mkdir(parents=True, exist_ok=True)
    ill.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        save_figure(fig, fig_dir / f"{name}.pdf", png_preview=True)
        shutil.copyfile(fig_dir / f"{name}.png", ill / f"{name}.png")
        plt.close(fig)

    if examples:
        w, h = apply_style(10, 1.0, aspect=0.95)
        fig, axes = plt.subplots(2, 2, figsize=(w, h), constrained_layout=True)
        for ax, (c, e) in zip(axes.ravel(), examples.items()):
            preds = {k: v for k, v in e["predictions"].items() if v is not None}
            forecast_plot(ax, e["t_input"], e["y_input"], e["t_output"], e["target"], preds,
                          bands={"Hybrid": tuple(e["bands"]["Hybrid simultaneous band"])})
            per = e["bands"]["Per-horizon intervals (Ec. 10)"]
            if per is not None:
                mid = [(a + b) / 2 for a, b in zip(*per)]
                ax.errorbar(e["t_output"], mid, yerr=[[m_ - a for m_, a in zip(mid, per[0])],
                                                      [b - m_ for m_, b in zip(mid, per[1])]],
                            fmt="none", ecolor="0.4", capsize=2, label="Per-horizon intervals")
            ax.set_xlabel(f"{c} ({e['group']}), year")
            if ax in axes[:, 0]:
                ax.set_ylabel("Unemployment rate (%)")
            if ax.get_legend():
                ax.get_legend().remove()
        handles, labels = axes[0, 0].get_legend_handles_labels()
        if "Hybrid simultaneous band" not in labels:
            from matplotlib.patches import Patch
            from matplotlib.collections import PolyCollection
            colls = [c for c in axes[0, 0].collections if isinstance(c, PolyCollection)]
            face = colls[0].get_facecolor()[0] if colls else "0.85"
            handles, labels = handles + [Patch(facecolor=face)], labels + ["Hybrid simultaneous band"]
        fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
        save(fig, "e16-trajectories")

    w, h = apply_style(10, 1.0, aspect=0.42)
    fig, axes = plt.subplots(1, 2, figsize=(w, h), constrained_layout=True)
    unbounded = [g for g in E16_GROUPS if any(tr34[g]["bonferroni_unbounded"].values())]
    bonf = "Bonferroni band" + (f" (unbounded: {', '.join(unbounded)})" if unbounded else "")
    names = (("Per-horizon intervals", "tr3"), ("Simultaneous band", "tr4"), (bonf, "bonferroni"))
    cov = {label: [tr34[g][k]["coverage"] for g in E16_GROUPS] for label, k in names}
    err = {label: [(tr34[g][k]["coverage"] - tr34[g][k]["low"], tr34[g][k]["high"] - tr34[g][k]["coverage"])
                   for g in E16_GROUPS] for label, k in names}
    grouped_bars(axes[0], list(E16_GROUPS), cov, errors=err)
    axes[0].axhline(0.9, color="0.5", linewidth=.6)
    axes[0].axhspan(*COVERAGE_RANGE, color="0.9", zorder=0)
    axes[0].set_ylim(0.6, 1.02)
    axes[0].set_ylabel("Joint coverage of trajectories")
    handles, labels = axes[0].get_legend_handles_labels()
    if axes[0].get_legend():
        axes[0].get_legend().remove()
    wid = {label: [float(np.mean(tr34[g][k]["width_by_h"])) if tr34[g][k]["width_by_h"] is not None else math.nan
                   for g in E16_GROUPS] for label, k in names}
    wid = {k: [x if math.isfinite(x) else math.nan for x in v] for k, v in wid.items()}
    grouped_bars(axes[1], list(E16_GROUPS), wid)
    axes[1].set_ylabel("Mean width over h (pp)")
    if axes[1].get_legend():
        axes[1].get_legend().remove()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    json.dump(dict(groups=E16_GROUPS, coverage=cov, interval=err, width=wid), open(ill / "e16-coverage.json", "w"),
              default=float)
    save(fig, "e16-coverage")


# ---------------------------------------------------------------- refits in parallel, probe

def dev_worker(year: int) -> dict:
    return refit_dev(year)


def heldout_worker(year: int) -> dict:
    return refit_heldout(year)


def run_refits(kind: str, folds, jobs: int) -> list:
    worker = dev_worker if kind == "dev" else heldout_worker
    folds = list(folds)
    if jobs > 1 and len(folds) > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(jobs, len(folds)),
                                 mp_context=multiprocessing.get_context("spawn")) as ex:
            out = list(ex.map(worker, folds))
    else:
        out = [worker(y) for y in folds]
    reproduction_table()
    return out


def training_size(keys, year: int) -> int:
    """Training origins of fold `year` (the rule of final.setup and lstnet.evaluate: first target before the year)."""
    return sum(1 for _, o in keys if o + 1 < 4 * year)


def probe(dev_fold: int = 2016, heldout_fold: int = 2023) -> dict:
    """Times one development refit of the hybrid and one held-out refit of the comparators in a scratch directory
    (nothing is kept but their timing and reproduction readings), and estimates the wall time of all refits with one
    process per fold, scaled by training size (+-20%)."""
    with tempfile.TemporaryDirectory() as tmp:
        t0 = time.time()
        dev = refit_dev(dev_fold, Path(tmp) / "dev")
        t1 = time.time()
        held = refit_heldout(heldout_fold, Path(tmp) / "heldout")
        t2 = time.time()
    ns = pipeline(WINDOW[1])
    keys = list(ns.sz.prepare()["keys"])
    sec = {("dev", y): (t1 - t0) * training_size(keys, y) / training_size(keys, dev_fold) for y in DEV_FOLDS}
    sec |= {("heldout", y): (t2 - t1) * training_size(keys, y) / training_size(keys, heldout_fold) for y in FOLDS}
    cpus = os.cpu_count() or 1
    units = sorted(sec.values(), reverse=True)
    lanes = [0.0] * min(cpus, len(units))
    for s in units:                                     # longest first onto the least loaded process
        lanes[lanes.index(min(lanes))] += s
    wall = max(lanes)
    out = dict(stage="e16-refits", device="cpu", device_name=platform.processor() or platform.machine(),
               threads=ns.torch.get_num_threads(), cpu_count=cpus, processes=len(lanes),
               probe=dict(dev_fold=dev_fold, dev_seconds=round(t1 - t0, 1), heldout_fold=heldout_fold,
                          heldout_seconds=round(t2 - t1, 1)),
               reproduction=dict(dev={k: v for k, v in dev.items() if k in ("fold", "admitted", "models")},
                                 heldout={k: v for k, v in held.items() if k in ("fold", "admitted", "models")}),
               scales=dict(dev_folds=len(DEV_FOLDS), heldout_folds=len(FOLDS), seeds=len(SEEDS), hybrid_starts=1),
               per_fold_seconds={f"{k}-{y}": round(v, 1) for (k, y), v in sec.items()},
               estimate_minutes=dict(low=round(0.8 * wall / 60, 1), high=round(1.2 * wall / 60, 1),
                                     sequential_high=round(1.2 * sum(units) / 60, 1),
                                     method="probe seconds x training-size ratio per fold; one process per fold, longest "
                                            "first on min(cpu_count, folds) processes; +-20%"),
               finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    out["placement"] = "local" if out["estimate_minutes"]["high"] <= 20 else "cloud"
    e16_dir().mkdir(parents=True, exist_ok=True)
    (e16_dir() / "timing.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


def main(argv=None):
    a = argparse.ArgumentParser(prog="trajectory")
    sub = a.add_subparsers(dest="cmd", required=True)
    for name, folds in (("refit-dev", DEV_FOLDS), ("refit-heldout", FOLDS)):
        p = sub.add_parser(name)
        p.add_argument("--fold", type=int, action="append", choices=folds)
        p.add_argument("--jobs", type=int, default=1)
    p = sub.add_parser("probe")
    p.add_argument("--dev-fold", type=int, default=2016, choices=DEV_FOLDS)
    p.add_argument("--heldout-fold", type=int, default=FOLDS[0], choices=FOLDS)
    sub.add_parser("report")
    o = a.parse_args(argv)
    if o.cmd in ("refit-dev", "refit-heldout"):
        kind = "dev" if o.cmd == "refit-dev" else "heldout"
        reps = run_refits(kind, o.fold or (DEV_FOLDS if kind == "dev" else FOLDS), o.jobs)
        print(json.dumps([{k: r[k] for k in ("fold", "admitted", "models", "seconds")} for r in reps], indent=1,
                         default=float))
    elif o.cmd == "probe":
        print(json.dumps(probe(o.dev_fold, o.heldout_fold), indent=1, default=float))
    else:
        print(json.dumps(report(), indent=1))


if __name__ == "__main__":
    from Unemployment_Forecast import trajectory as _module      # spawned workers pickle the package's functions
    _module.main()
