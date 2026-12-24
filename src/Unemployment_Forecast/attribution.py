"""E17 of experiments protocol v12: exploratory attribution of the E16 forecast trajectories and its local biplot.

Part A attributes the forecast path, not its error. The 252 held-out trajectories are E16's (`trajectory`: the fold
model whose year holds the origin's first target, seeds 801-803 averaged), and their exact group Shapley values over
the input groups (Ec. 7, P9; nine without GDP growth, ten with it) are READ from the stored E14 attributions `Results/runs/<Y>/shapley.npz` at the
trajectory's row of its own fold file Y = fold_of(origin): that row is the trajectory's own fold model at all four
horizons under the same masks, seed-averaged (finding of 2026-12-19, S4), so nothing is recomputed. Shapley values
are linear in the attributed output, so

    level value of group g = mean over h = 1..4 of phi_g,h        (the level is the mean of the four forecasts)
    shape value of group g = phi_g,4 - phi_g,1                    (the shape is the h4 forecast minus the h1 forecast)

Efficiency per trajectory, within 1e-6 pp: sum_g level_g + mean_h empty_h + origin level = mean_h path_h and
sum_g shape_g + (empty_4 - empty_1) = path_4 - path_1, where `empty` is the all-missing output the file stores (the
network forecasts relative to the origin level) and the origin level is `unrounded.npz` `__y__` minus `shapley.npz`
`y` (finite cells, identical across h). The h1 values are re-read from the fold file of the h1 target's year, which is
the same file: the reproduction of E14 at one quarter holds by construction and is checked anyway. A trajectory that
breaks a check is excluded with its largest residual; more than one excluded trajectory stops the reading.

A1: shares of the absolute level and shape attribution by input group and E16 group, beside E14's per-horizon shares
(`heldout.attribution_shares`). A2/TA1: in Europe, each economy holding both missed and covered trajectories under
E16's TR3 (per-horizon intervals centred on the trajectory, v11) gives the mean share of the absolute level attribution
per input group over each kind; the exact two-sided Wilcoxon signed-rank test of missed minus covered per input group,
the rank-biserial correlation with its economy-bootstrap 95% interval (2,000 draws, seed 0), Benjamini-Hochberg over
the groups (nine, or ten with GDP); run only with at least 10 paired economies. Part B (TA2) lives in `ulbiplot`.

Commands (target interpreter, from the repository root, with PYTHONPATH=src):
    python -m Unemployment_Forecast.attribution probe [--out DIR]     timing probe on fold 2023 (Results/e17/timing.json)
    python -m Unemployment_Forecast.attribution report [--out DIR]    Part A and Part B, tables, rows, figures
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import platform
import shutil
import time
from pathlib import Path

import numpy as np

from Unemployment_Forecast import heldout as H
from Unemployment_Forecast import trajectory as T
from Unemployment_Forecast import ulbiplot as U

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v12.md",
    "sections": ["E17"],
    "experiments": ["E17"],
    "equations": ["7"],
    "invariants": ["level_and_shape_efficiency", "level_and_shape_linear", "origin_level_is_the_constant_offset",
                   "h1_reproduces_stored_e14", "more_than_one_exclusion_stops_reading",
                   "shares_of_absolute_attribution", "rank_biserial_matches_signed_ranks",
                   "pairing_needs_ten_economies", "ta1_partial_when_the_interval_spans_zero"],
}

PROTOCOL = "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v12.md"
# (name stored in shapley.npz, protocol table label, significance slug), in the order of the protocol's tables
GROUP_ROWS = (("own unemployment history", "Own unemployment history", "own-history"),
              ("youth and prime-age unemployment", "Youth and prime-age unemployment", "youth-prime"),
              ("participation and employment", "Participation and employment", "participation-employment"),
              ("long-term unemployment share", "Long-term share", "long-term"),
              ("education composition", "Education composition", "education-composition"),
              ("unemployment by education", "Unemployment by education", "unemployment-education"),
              ("labour-market flows", "Flows", "flows"),
              ("country identity", "Country identity", "country-identity"),
              ("regime flags (break, COVID)", "Break and pandemic flags", "flags"))
LABELS = tuple(label for _, label, _ in GROUP_ROWS)
GDP_ROW = ("GDP growth", "GDP growth", "gdp-growth")            # the tenth group of protocol v15, when stored
SHORT = dict(zip(LABELS + (GDP_ROW[1],), ("Own history", "Youth, prime-age", "Participation", "Long-term share", "Education comp.",
                          "Unemp. by education", "Flows", "Country identity", "Flags", "GDP growth")))
TOLERANCE = 1e-6                    # efficiency and reproduction, percentage points
MIN_PAIRS = 10
BOOT_DRAWS = 2000
BOOT_SEED = 0
ALPHA = 0.05
TA1_TEST = "Wilcoxon signed-rank, exact, per economy"
TA2_TEST = "economy relabelling, one-sided"
CORRECTION = "Benjamini–Hochberg (exploratory family)"


# ---------------------------------------------------------------- path quantities (linear functionals)

def level(x) -> np.ndarray:
    """The level of a four-horizon quantity: its mean over h = 1..4 (last axis)."""
    return np.asarray(x, dtype=np.float64).mean(-1)


def shape(x) -> np.ndarray:
    """The shape of a four-horizon quantity: h4 minus h1 (last axis)."""
    x = np.asarray(x, dtype=np.float64)
    return x[..., 3] - x[..., 0]


def efficiency_residuals(phi, empty, origin, path) -> tuple:
    """Per trajectory: sum_g level(phi_g) + level(empty) + origin - level(path), and
    sum_g shape(phi_g) + shape(empty) - shape(path); phi (n, G, 4), empty and path (n, 4), origin (n,)."""
    phi = np.asarray(phi, dtype=np.float64)
    lev = level(phi).sum(1) + level(empty) + np.asarray(origin, dtype=np.float64) - level(path)
    shp = shape(phi).sum(1) + shape(empty) - shape(path)
    return lev, shp


def per_horizon_residuals(phi, empty, origin, path) -> float:
    """Largest |sum_g phi_g,h + empty_h + origin - path_h| over trajectories and horizons: the per-horizon efficiency
    that stands beside the h1 reproduction, which holds by construction."""
    phi = np.asarray(phi, dtype=np.float64)
    res = phi.sum(1) + np.asarray(empty) + np.asarray(origin, dtype=np.float64)[:, None] - np.asarray(path)
    return float(np.max(np.abs(res)))


def e14_shares_by(files, group_of) -> tuple:
    """E14's shares of the absolute attribution per input group and horizon over the scored cells of `files`,
    pooled over the groups `group_of(country)` names (E16's three groups): ratios of pooled sums, so the Pacific
    Alliance and Other Latin America pool exactly into Latin America."""
    names, by = None, {}
    for f in files:
        z = np.load(f)
        names = [str(g) for g in z["groups"]]
        for i, key in enumerate(z["keys"]):
            g = group_of(str(key).split("|")[0])
            phi = np.nan_to_num(np.abs(z["phi"][i]) * ~np.isnan(z["y"][i])[None, :])
            by[g] = by.get(g, np.zeros(phi.shape)) + phi
    with np.errstate(invalid="ignore", divide="ignore"):
        return names, {g: v / v.sum(0, keepdims=True) for g, v in by.items()}


def manifest() -> dict:
    """The run's code commit, module digest and the versions of the libraries that shape the readings and layout."""
    from importlib.metadata import PackageNotFoundError, version
    libs = {}
    for name in ("numpy", "scipy", "scikit-learn", "umap-learn", "numba", "pynndescent", "matplotlib"):
        try:
            libs[name] = version(name)
        except PackageNotFoundError:
            libs[name] = None
    return dict(git=H.git_state(), module=H.sha256(Path(__file__)), ulbiplot=H.sha256(Path(U.__file__)),
                python=platform.python_version(), libraries=libs)


def origin_level(outcome_row, delta_row) -> tuple:
    """The origin level a stored row is relative to: outcome minus the stored target delta over the finite cells,
    with the spread of those differences (zero when the offset is one constant)."""
    d = np.asarray(outcome_row, dtype=np.float64) - np.asarray(delta_row, dtype=np.float64)
    d = d[np.isfinite(d)]
    if not len(d):
        raise ValueError("no finite cell to read the origin level from")
    return float(d.mean()), float(d.max() - d.min())


# ---------------------------------------------------------------- stored attributions

def rows_for(names) -> tuple:
    """The protocol's table rows for the stored input groups: nine, plus GDP growth when the run holds it."""
    return GROUP_ROWS + (GDP_ROW,) if GDP_ROW[0] in names else GROUP_ROWS


def shapley_files() -> dict:
    return {y: H.RESULTS / "runs" / str(y) / "shapley.npz" for y in H.FOLDS}


def _index(z, key_field: str) -> dict:
    return {str(k): i for i, k in enumerate(z[key_field])}


def read_attributions(trajs: list, shap_files: dict, unr_files: dict) -> list:
    """For every trajectory, the stored row of its own fold file Y = fold_of(origin): phi (9, 4), the all-missing
    output (4,), the origin level, and the trajectory's path (its seed-mean forecasts)."""
    cache = {}
    out = []
    for t in trajs:
        y = T.fold_of(t["origin"])
        if y not in cache:
            z, u = np.load(shap_files[y]), np.load(unr_files[y])
            cache[y] = (z, u, _index(z, "keys"), _index(u, "__keys__"))
        z, u, iz, iu = cache[y]
        key = f"{t['country']}|{t['origin']}"
        if key not in iz or key not in iu:
            raise SystemExit(f"E17_ROW_MISSING: {key} has no row in the fold-{y} files")
        i, j = iz[key], iu[key]
        lvl, spread = origin_level(u["__y__"][j], z["y"][i])
        out.append(dict(country=t["country"], origin=int(t["origin"]), fold=y, group=t.get("group"),
                        names=tuple(str(g) for g in z["groups"]), phi=np.asarray(z["phi"][i], dtype=np.float64),
                        empty=np.asarray(z["empty"][i], dtype=np.float64), origin_level=lvl, origin_spread=spread,
                        path=np.asarray(t["f"], dtype=np.float64), y=t.get("y")))
    return out


def h1_reproduction(records: list, shap_files: dict) -> np.ndarray:
    """|record phi at h1 - stored E14 value of the cell (country, origin, h1)|, the cell read from the fold file of
    its target year (E14 stores each cell in the fold of its target year)."""
    cache, res = {}, []
    for r in records:
        year = (r["origin"] + 1) // 4
        if year not in cache:
            z = np.load(shap_files[year])
            cache[year] = (z, _index(z, "keys"))
        z, iz = cache[year]
        i = iz[f"{r['country']}|{r['origin']}"]
        if not np.isfinite(z["y"][i][0]):
            raise SystemExit(f"E17_H1_NOT_SCORED: {r['country']}|{r['origin']} h1 is not a scored cell of fold {year}")
        res.append(float(np.max(np.abs(r["phi"][:, 0] - z["phi"][i][:, 0]))))
    return np.array(res)


def exclusions(keys: list, level_res, shape_res, h1_res, tol: float = TOLERANCE) -> dict:
    """Trajectories breaking a check, each with its largest residual; more than one stops the reading."""
    out = []
    for k, a, b, c in zip(keys, np.abs(level_res), np.abs(shape_res), np.abs(h1_res)):
        broken = [name for name, v in (("level", a), ("shape", b), ("h1", c)) if not v <= tol]
        if broken:
            out.append(dict(key=k, checks=broken, residual=float(np.nanmax([a, b, c])) if np.isfinite([a, b, c]).any() else float("nan")))
    return dict(excluded=out, stopped=len(out) > 1)


# ---------------------------------------------------------------- shares

def abs_shares(values, labels, order) -> dict:
    """Share of the absolute attribution by input group (columns), pooled over the rows of each label."""
    v, labels = np.abs(np.asarray(values, dtype=np.float64)), np.asarray(labels)
    out = {}
    for g in order:
        s = v[labels == g].sum(0)
        out[g] = s / s.sum() if s.sum() > 0 else np.full(v.shape[1], np.nan)
    return out


def row_shares(values) -> np.ndarray:
    """Per row, the share of each column in the row's absolute attribution."""
    v = np.abs(np.asarray(values, dtype=np.float64))
    return v / v.sum(1, keepdims=True)


def economy_pairs(shares, countries, status) -> dict:
    """Per economy holding both kinds: (mean share vector over its missed trajectories, over its covered ones).
    `status` is True for a covered trajectory, False for a missed one, None when it has no TR3 reading."""
    by = {}
    for s, c, st in zip(np.asarray(shares), countries, status):
        if st is None:
            continue
        by.setdefault(c, {True: [], False: []})[bool(st)].append(s)
    return {c: (np.mean(v[False], 0), np.mean(v[True], 0)) for c, v in sorted(by.items()) if v[False] and v[True]}


def rank_biserial(d) -> float:
    """Matched-pairs rank-biserial correlation (W+ - W-) / (W+ + W-), zeros dropped, average ranks of |d|."""
    from scipy.stats import rankdata
    d = np.asarray(d, dtype=np.float64)
    d = d[d != 0]
    if not len(d):
        return math.nan
    r = rankdata(np.abs(d))
    wp, wm = r[d > 0].sum(), r[d < 0].sum()
    return float((wp - wm) / (wp + wm))


def economy_bootstrap(d, stat, draws: int = BOOT_DRAWS, seed: int = BOOT_SEED) -> tuple:
    """Percentile 95% interval of `stat` over economies resampled with replacement (generator `seed`): the sorted
    draws at positions round(0.025 B) and B - 1 - round(0.025 B), as E16 reads its 2,000 draws (50 and 1949)."""
    d = np.asarray(d)
    rng = np.random.default_rng(seed)
    vals = np.array([stat(d[rng.integers(0, len(d), len(d))]) for _ in range(draws)])
    vals = np.sort(vals[np.isfinite(vals)])
    if not len(vals):
        return math.nan, math.nan
    lo = int(round(0.025 * len(vals)))
    return float(vals[lo]), float(vals[len(vals) - 1 - lo])


def a2_test(pairs: dict, names, min_pairs: int = MIN_PAIRS, draws: int = BOOT_DRAWS, seed: int = BOOT_SEED) -> dict:
    """Per input group: paired economies, median shares over missed and covered, the rank-biserial correlation of
    missed minus covered with its economy-bootstrap interval, and, only with at least `min_pairs` economies, the
    exact two-sided Wilcoxon signed-rank p-value and its Benjamini-Hochberg adjustment over the groups."""
    from scipy.stats import wilcoxon
    econ = sorted(pairs)
    mis = np.array([pairs[c][0] for c in econ]).reshape(len(econ), len(names))
    cov = np.array([pairs[c][1] for c in econ]).reshape(len(econ), len(names))
    n, tested = len(econ), len(econ) >= min_pairs
    rows, ps = {}, {}
    for j, name in enumerate(names):
        d = mis[:, j] - cov[:, j]
        lo, hi = economy_bootstrap(d, rank_biserial, draws, seed) if n else (math.nan, math.nan)
        row = dict(tested=tested, n=n, median_missed=float(np.median(mis[:, j])) if n else math.nan,
                   median_covered=float(np.median(cov[:, j])) if n else math.nan,
                   rank_biserial=rank_biserial(d) if n else math.nan, ci_low=lo, ci_high=hi, statistic=None,
                   p_value=None, p_adjusted=None)
        if tested:
            if np.all(d == 0):
                row.update(statistic=0.0, p_value=1.0)
            else:
                w = wilcoxon(d, alternative="two-sided", method="exact")
                row.update(statistic=float(w.statistic), p_value=float(w.pvalue))
            ps[name] = row["p_value"]
        rows[name] = row
    for name, p in (H.bh(ps) if ps else {}).items():
        rows[name]["p_adjusted"] = float(p)
    return rows


def ta1_verdict(rows: dict, n_pairs: int, stopped: bool) -> str:
    """v12 hypothesis matrix for TA1."""
    if stopped or n_pairs < MIN_PAIRS:
        return "inconclusive"
    hits = [r for r in rows.values() if r["tested"] and r["p_adjusted"] is not None and r["p_adjusted"] < ALPHA]
    if not hits:
        return "not_supported"
    return "supported" if any(r["ci_low"] > 0 or r["ci_high"] < 0 for r in hits) else "partially_supported"


# ---------------------------------------------------------------- output helpers

def _num(x, d=3):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return ""
    return f"{x:.{d}f}"


def _write_table(tables: Path, name: str, title: str, head: list, md_rows: list, csv_rows: list, note: str = "") -> None:
    (tables / f"{name}.md").write_text(f"### {title}\n\n" + H.table(head, md_rows) + (f"\n{note}\n" if note else ""))
    H.write_csv(tables / f"{name}.csv", [dict(zip(head, r)) for r in csv_rows])


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not math.isfinite(float(x)) else float(x)
    return x


def _dump(path: Path, obj) -> None:
    path.write_text(json.dumps(_clean(obj), indent=1) + "\n")


# ---------------------------------------------------------------- the report

def load(groups_loaded: bool = False) -> tuple:
    """The E16 trajectories and their stored attributions."""
    if not groups_loaded:
        H.load_groups()
    paths, outcomes = T.npz_trajectories(T.heldout_files())
    trajs = T.scored(T.trajectories(paths, outcomes))
    return trajs, read_attributions(trajs, shapley_files(), T.heldout_files())


def report(out: Path | None = None, seeds=U.SEEDS, relabellings: int = U.RELABELLINGS, draws: int = BOOT_DRAWS,
           figures: bool = True) -> dict:
    """Part A and Part B from the stored held-out run; writes `<out>/e17/summary.json`, `<out>/e17/tables/`,
    `<out>/significance-e17.json`, `<out>/illustrative/e17-*` and `<out>/figures/e17-*` (out: Results/)."""
    t0 = time.time()
    out = H.RESULTS if out is None else Path(out)
    e17, tables, ill = out / "e17", out / "e17" / "tables", out / "illustrative"
    for d in (tables, ill):
        d.mkdir(parents=True, exist_ok=True)
    trajs, recs = load()
    names = recs[0]["names"]
    rows = rows_for(names)
    labels = tuple(label for _, label, _ in rows)
    if any(r["names"] != names for r in recs) or set(names) != {g for g, _, _ in rows}:
        raise SystemExit(group_count_error(names, [g for g, _, _ in rows]))
    order = [names.index(g) for g, _, _ in rows]           # stored order -> protocol order
    keys = [(r["country"], r["origin"]) for r in recs]
    phi = np.stack([r["phi"] for r in recs])[:, order]
    empty = np.stack([r["empty"] for r in recs])
    origin = np.array([r["origin_level"] for r in recs])
    path = np.stack([r["path"] for r in recs])
    lev_res, shp_res = efficiency_residuals(phi, empty, origin, path)
    h1_res = h1_reproduction(recs, shapley_files())
    per_h = per_horizon_residuals(phi, empty, origin, path)
    spread = max(r["origin_spread"] for r in recs)
    excl = exclusions(keys, lev_res, shp_res, h1_res)
    bad = {tuple(e["key"]) for e in excl["excluded"]}
    keep = np.array([k not in bad for k in keys])
    checks = dict(trajectories=len(recs), tolerance=TOLERANCE, origin_level_spread=spread, stopped=excl["stopped"],
                  excluded=excl["excluded"],
                  level=dict(largest_residual=float(np.max(np.abs(lev_res))), excluded=sum("level" in e["checks"] for e in excl["excluded"])),
                  shape=dict(largest_residual=float(np.max(np.abs(shp_res))), excluded=sum("shape" in e["checks"] for e in excl["excluded"])),
                  h1=dict(largest_residual=float(np.max(np.abs(h1_res))), excluded=sum("h1" in e["checks"] for e in excl["excluded"]),
                          reading="the h1 values are the rows E14 stored for these cells (the same fold file), "
                                  "so this reproduction holds by construction; it is re-read and checked anyway"),
                  per_horizon=dict(largest_residual=per_h,
                                   reading="sum of the group values plus the empty value plus the origin level "
                                           "against the forecast at each of h = 1 to 4; reported beside the check rows, "
                                           "excludes nothing"))
    _write_table(tables, "e17-checks", "E17. Reproduction and efficiency rule (pp, tolerance 1e-6)",
                 ["Check", "Trajectories", "Largest residual", "Excluded"],
                 [[n, len(recs), f"{checks[k]['largest_residual']:.2e}", checks[k]["excluded"]] for n, k in
                  (("Efficiency, level", "level"), ("Efficiency, shape", "shape"),
                   ("Reproduction of the E14 values at one quarter", "h1"))],
                 [[n, len(recs), checks[k]["largest_residual"], checks[k]["excluded"]] for n, k in
                  (("Efficiency, level", "level"), ("Efficiency, shape", "shape"),
                   ("Reproduction of the E14 values at one quarter", "h1"))],
                 note=f"Origin level = unrounded `__y__` minus stored `y`; largest spread across horizons {spread:.2e} pp. "
                      "More than one excluded trajectory stops the reading.")
    params = [["UMAP dimensions", 2], ["UMAP minimum distance", U.MIN_DIST], ["UMAP neighbours", U.n_neighbors(int(keep.sum()))],
              ["UMAP seeds", ", ".join(map(str, seeds))], ["K-means clusters", "3 to 6 by mean silhouette"],
              ["K-means initialisations", U.N_INIT], ["Relabellings", f"{relabellings:,}"],
              ["Bootstrap draws", f"{draws:,}"], ["Minimum paired economies for A2", MIN_PAIRS]]
    _write_table(tables, "e17-parameters", "E17. Parameters", ["Parameter", "Value"], params, params)
    if excl["stopped"]:
        return _stopped(out, e17, checks, seeds, t0, rows)

    groups = np.array([r["group"] for r in recs])
    lvl, shp = level(phi), shape(phi)
    # A1
    sh_l = abs_shares(lvl[keep], groups[keep], T.E16_GROUPS)
    sh_s = abs_shares(shp[keep], groups[keep], T.E16_GROUPS)
    all_l, all_s = abs_shares(lvl[keep], np.zeros(keep.sum()), (0,))[0], abs_shares(shp[keep], np.zeros(keep.sum()), (0,))[0]
    pct = lambda x: "" if not math.isfinite(x) else f"{100 * x:.1f}%"
    a1_md = [[labels[i]] + [pct(sh_l[g][i]) for g in T.E16_GROUPS] + [pct(sh_s[g][i]) for g in T.E16_GROUPS] for i in range(len(labels))]
    a1_csv = [[labels[i]] + [float(sh_l[g][i]) for g in T.E16_GROUPS] + [float(sh_s[g][i]) for g in T.E16_GROUPS] for i in range(len(labels))]
    _write_table(tables, "e17-shares", "E17. A1, share of the absolute level and shape attribution by input group and group of economies",
                 ["Input group", "Level share Europe", "Level share Balkans", "Level share Latin America",
                  "Shape share Europe", "Shape share Balkans", "Shape share Latin America"], a1_md, a1_csv,
                 note=f"Pooled over the {int(keep.sum())} held-out trajectories: per group of economies, the sum over its "
                      "trajectories of |group value| divided by the sum over all input groups. E14's per-horizon shares "
                      "are in `e17-e14-reference`.")
    names14, sh14 = H.attribution_shares(list(shapley_files().values()))
    o14 = [list(names14).index(g) for g, _, _ in rows]
    ref_head = ["Input group", "Share h1", "Share h2", "Share h3", "Share h4"]
    _write_table(tables, "e17-e14-reference", "E17. A1 reference, E14 shares of the absolute attribution by horizon (all held-out forecasts)",
                 ref_head, [[labels[i]] + [pct(sh14["all"][o14[i], h]) for h in range(4)] for i in range(len(labels))],
                 [[labels[i]] + [float(sh14["all"][o14[i], h]) for h in range(4)] for i in range(len(labels))],
                 note="E14 pools every scored cell in the fold of its target year (`heldout.attribution_shares`); the shares "
                      "by E16 group of economies are in `e17-e14-reference-groups`.")
    names3, sh3 = e14_shares_by(list(shapley_files().values()), T.group_of)
    o3 = [names3.index(g) for g, _, _ in rows]
    head3 = ["Input group"] + [f"{grp} h{h + 1}" for grp in T.E16_GROUPS for h in range(4)]
    _write_table(tables, "e17-e14-reference-groups",
                 "E17. A1 reference, E14 shares of the absolute attribution by horizon and E16 group of economies",
                 head3, [[labels[i]] + [pct(sh3[grp][o3[i], h]) for grp in T.E16_GROUPS for h in range(4)] for i in range(len(labels))],
                 [[labels[i]] + [float(sh3[grp][o3[i], h]) for grp in T.E16_GROUPS for h in range(4)] for i in range(len(labels))],
                 note="E14's stored attributions pooled over E16's three groups (scored cells in the fold of their "
                      "target year); shares are ratios of pooled sums.")
    e14_groups = {g: {labels[i]: [float(v) for v in sh3[g][o3[i]]] for i in range(len(labels))} for g in T.E16_GROUPS}

    # A2 / TA1
    iv = T.per_horizon_intervals()
    europe = [i for i, r in enumerate(recs) if r["group"] == "Europe" and keep[i]]
    status = [T.tr3_hit(trajs[i], iv, centred=True) for i in europe]
    rows_sh = row_shares(lvl[europe])
    pairs = economy_pairs(rows_sh, [recs[i]["country"] for i in europe], status)
    a2 = a2_test(pairs, labels, draws=draws, seed=BOOT_SEED)
    n_pairs = len(pairs)
    ta1 = ta1_verdict(a2, n_pairs, stopped=False)
    ta1_reason = (f"{n_pairs} paired European economies, fewer than {MIN_PAIRS}: shares reported without a test"
                  if n_pairs < MIN_PAIRS else
                  "criterion: a BH-adjusted p below 0.05 for at least one input group; partial when every such group's "
                  "rank-biserial interval spans zero")
    a2_md = [[n, r["n"], _num(r["median_missed"]), _num(r["median_covered"]), _num(r["rank_biserial"]),
              f"[{_num(r['ci_low'])}, {_num(r['ci_high'])}]", _num(r["p_value"], 4) or "no test",
              _num(r["p_adjusted"], 4) or "no test"] for n, r in a2.items()]
    a2_csv = [[n, r["n"], r["median_missed"], r["median_covered"], r["rank_biserial"],
               f"[{r['ci_low']}, {r['ci_high']}]", r["p_value"], r["p_adjusted"]] for n, r in a2.items()]
    missed_n = sum(1 for s in status if s is False)
    _write_table(tables, "e17-a2", "E17. A2, share of the absolute level attribution over missed and covered trajectories, Europe",
                 ["Input group", "Paired economies", "Median share, missed", "Median share, covered", "Rank-biserial",
                  "Interval", "Raw p", "Adjusted p"], a2_md, a2_csv,
                 note=f"TR3 status from the per-horizon 90% intervals centred on the trajectory (v11). {len(europe)} European "
                      f"trajectories, {missed_n} missed; {n_pairs} economies hold both kinds ({', '.join(sorted(pairs))}). "
                      f"Rank-biserial: missed minus covered, economy-bootstrap 95% interval ({draws:,} draws, seed 0), "
                      f"descriptive. TA1: **{ta1}** ({ta1_reason}).")

    # Part B
    X, fnames = U.features(lvl[keep], shp[keep], labels)
    kept = [k for k, m in zip(keys, keep) if m]
    econs = sorted({c for c, _ in kept})
    point_econ = np.array([econs.index(c) for c, _ in kept])
    econ_groups = np.array([T.E16_GROUPS.index(T.group_of(c)) for c in econs])
    pb = U.part_b(X, fnames, point_econ, econ_groups, seeds, relabellings)
    s0 = pb["seeds"][seeds[0]]
    st_md, st_csv = [], []
    for s in seeds:
        r = pb["seeds"][s]
        st_md.append([f"Seed {s}", r["k"], _num(r["silhouette"]), _num(r["ami"]), _num(r["p_value"], 4), _num(r["ari"]), _num(r["trust"])])
        st_csv.append([f"Seed {s}", r["k"], r["silhouette"], r["ami"], r["p_value"], r["ari"], r["trust"]])
    b3 = pb["raw"]
    st_md.append(["Attribution space, no embedding", b3["k"], _num(b3["silhouette"]), _num(b3["ami"]), _num(b3["p_value"], 4),
                  _num(b3["ari"]), "not applicable"])
    st_csv.append(["Attribution space, no embedding", b3["k"], b3["silhouette"], b3["ami"], b3["p_value"], b3["ari"], None])
    ta2 = pb["verdict"]
    below = sum(pb["seeds"][s]["p_value"] < ALPHA for s in seeds)
    _write_table(tables, "e17-stability", "E17. B1-B3, agreement of the K-means clusters with the three groups of economies, per UMAP seed",
                 ["UMAP seed", "Clusters", "Silhouette", "Adjusted mutual information", "Relabelling p",
                  "Adjusted Rand index", "Trustworthiness"], st_md, st_csv,
                 note=f"Relabelling p: one-sided, {relabellings:,} relabellings of the {len(econs)} economies into groups of "
                      f"sizes {', '.join(f'{T.E16_GROUPS[g]} {int((econ_groups == g).sum())}' for g in range(3))}, each "
                      f"economy's trajectories moving together, generator seed 0. Seed-0 relabelling median AMI "
                      f"{s0['null_median']:.3f}. p below 0.05 in {below} of {len(seeds)} seeds. TA2: **{ta2}**.")
    letters = "ABCDEF"
    cl_md, cl_csv, clusters = [], [], {}
    pt_groups = np.array([T.E16_GROUPS[econ_groups[e]] for e in point_econ])
    for d, b in pb["biplots"].items():
        idx = s0["labels"] == d
        counts = [int((pt_groups[idx] == g).sum()) for g in T.E16_GROUPS]
        name = f"Cluster {letters[d]}"
        cl_md.append([name, b["n"], *counts, "; ".join(b["leading"])])
        cl_csv.append([name, b["n"], *counts, "; ".join(b["leading"])])
        clusters[name] = dict(trajectories=b["n"], **dict(zip(T.E16_GROUPS, counts)), leading=b["leading"],
                              ranking=dict(zip(fnames, b["ranking"].tolist())), error_aligned=b["error_aligned"],
                              error_identity=b["error_identity"],
                              economies=sorted({c for (c, _), m in zip(kept, idx) if m}))
    _write_table(tables, "e17-clusters", f"E17. Seed-0 clusters ({s0['k']} by mean silhouette) and their leading input groups",
                 ["Cluster", "Trajectories", "Europe", "Balkans", "Latin America", "Leading input groups"], cl_md, cl_csv,
                 note="Leading input groups: the three largest relevances of Eq. 7 as the authors' code computes it, the "
                      "softmax over input groups of sum_k |V_pk ev_k| over the cluster's two principal components.")

    # significance rows
    sig, sig_md = [], []
    for (_, label, slug) in rows:
        r = a2[label]
        row = dict(comparison=f"E17-TA1-{slug}", test=TA1_TEST, statistic=r["statistic"], p_value=r["p_value"],
                   p_adjusted=r["p_adjusted"], correction=CORRECTION, effect_size=r["rank_biserial"],
                   effect_size_name="rank-biserial correlation, missed minus covered (per economy)",
                   ci_low=r["ci_low"], ci_high=r["ci_high"], n=r["n"], alpha=ALPHA, hypothesis="TA1", experiment="E17",
                   tested=r["tested"], median_share_missed=r["median_missed"], median_share_covered=r["median_covered"],
                   verdict=ta1, reading=None if r["tested"] else ta1_reason)
        sig.append(row)
        sig_md.append([row["comparison"], TA1_TEST, _num(r["statistic"], 1) or "no test", _num(r["p_value"], 4) or "no test",
                       _num(r["p_adjusted"], 4) or "no test", CORRECTION, _num(r["rank_biserial"]),
                       f"[{_num(r['ci_low'])}, {_num(r['ci_high'])}]", r["n"], ALPHA])
    sig.append(dict(comparison="E17-TA2-ami", test=TA2_TEST, statistic=s0["ami"], p_value=s0["p_value"], p_adjusted=None,
                    correction="none", effect_size=s0["ami"],
                    effect_size_name="adjusted mutual information, seed-0 K-means clusters against the three groups",
                    ci_low=None, ci_high=None, n=int(keep.sum()), alpha=ALPHA, hypothesis="TA2", experiment="E17",
                    relabellings=relabellings, null_median=s0["null_median"], seeds_below_alpha=below,
                    p_by_seed={str(s): pb["seeds"][s]["p_value"] for s in seeds},
                    ami_by_seed={str(s): pb["seeds"][s]["ami"] for s in seeds}, ari=s0["ari"], verdict=ta2))
    sig_md.append(["E17-TA2-ami", TA2_TEST, _num(s0["ami"]), _num(s0["p_value"], 4), "none", "none", _num(s0["ami"]),
                   "", int(keep.sum()), ALPHA])
    _dump(out / "significance-e17.json", sig)
    _write_table(tables, "e17-significance", "E17. Significance rows (exploratory)",
                 ["Comparison", "Test", "Statistic", "Raw p", "Adjusted p", "Correction", "Effect size", "Interval", "n", "alpha"],
                 sig_md, [[r["comparison"], r["test"], r["statistic"], r["p_value"], r["p_adjusted"], r["correction"],
                           r["effect_size"], f"[{r['ci_low']}, {r['ci_high']}]" if r["ci_low"] is not None else None,
                           r["n"], r["alpha"]] for r in sig])

    # illustrative raw material: (c) examples, (d) the seed-0 embedding with its overlays
    cyc = U.cycle_points(kept)
    examples = _examples(recs, lvl, shp, labels)
    _dump(ill / "e17-examples.json", examples)
    st_all = {k: None for k in kept}
    for i, s in zip(europe, status):
        st_all[keys[i]] = s
    tr3 = ["covered" if st_all[k] is True else "missed" if st_all[k] is False else "not applicable" for k in kept]
    phase = [cyc["phase"][f"{c}|{o}"] for c, o in kept]
    arrows = {f"Cluster {letters[d]}": dict(centre=b["centre"], arrows=b["arrows"], loadings=b["loadings"],
                                            linear=b["linear"], translation=b["translation"], ranking=b["ranking"],
                                            leading=b["leading"]) for d, b in pb["biplots"].items()}
    emb = dict(projection="UMAP", umap_seed=seeds[0], kmeans_seed=U.KMEANS_SEED, n_neighbors=pb["n_neighbors"],
               min_dist=U.MIN_DIST, metric="euclidean", compatibility_layout=True, features=fnames,
               keys=[f"{c}|{o}" for c, o in kept], coords=s0["coords"], clusters=[f"Cluster {letters[d]}" for d in s0["labels"]],
               group=list(pt_groups), tr3=tr3, phase_degrees=phase, biplots=arrows,
               phase_reading=dict(plane=U.LTU_PLANE, centre=cyc["centre"], economies_with_plane=cyc["economies"],
                                  missing=[k for k, p in zip(emb_keys(kept), phase) if p is None]))
    _dump(ill / "e17-embedding.json", emb)
    np.savez_compressed(ill / "e17-embedding.npz", keys=np.array(emb["keys"]), coords=s0["coords"], features=X,
                        feature_names=np.array(fnames), clusters=s0["labels"], group=pt_groups, tr3=np.array(tr3),
                        phase_degrees=np.array([np.nan if p is None else p for p in phase]),
                        **{f"arrows_{letters[d]}": b["arrows"] for d, b in pb["biplots"].items()},
                        **{f"centre_{letters[d]}": b["centre"] for d, b in pb["biplots"].items()})
    shares_json = dict(groups=T.E16_GROUPS, input_groups=labels,
                       level={g: sh_l[g] for g in T.E16_GROUPS}, shape={g: sh_s[g] for g in T.E16_GROUPS},
                       level_all=all_l, shape_all=all_s, e14_by_horizon_all={labels[i]: sh14["all"][o14[i]] for i in range(len(labels))})
    _dump(ill / "e17-shares.json", shares_json)
    if figures:
        draw(out, shares_json, emb, examples)

    summary = dict(stage="full", experiment="E17", exploratory=True, protocol=PROTOCOL, window=["2023Q1", "2025Q4"],
                   trajectories=len(recs), trajectories_read=int(keep.sum()), checks=checks,
                   verdicts=dict(TA1=ta1, TA2=ta2),
                   verdict_reasons=dict(TA1=ta1_reason,
                                        TA2=f"relabelling p below 0.05 in {below} of {len(seeds)} UMAP seeds; seed-0 AMI "
                                            f"{s0['ami']:.4f} against a relabelling median of {s0['null_median']:.4f}"),
                   headline=dict(paired_european_economies=n_pairs, paired_economies=sorted(pairs),
                                 european_trajectories=len(europe), european_missed=missed_n,
                                 seed0_clusters=s0["k"], seed0_silhouette=s0["silhouette"],
                                 ami_by_seed={str(s): pb["seeds"][s]["ami"] for s in seeds},
                                 p_by_seed={str(s): pb["seeds"][s]["p_value"] for s in seeds},
                                 ari_by_seed={str(s): pb["seeds"][s]["ari"] for s in seeds},
                                 trustworthiness_by_seed={str(s): pb["seeds"][s]["trust"] for s in seeds},
                                 clusters_by_seed={str(s): pb["seeds"][s]["k"] for s in seeds},
                                 raw_space=dict(k=b3["k"], ami=b3["ami"], p_value=b3["p_value"], ari=b3["ari"],
                                                silhouette=b3["silhouette"]),
                                 efficiency_level=checks["level"]["largest_residual"],
                                 efficiency_shape=checks["shape"]["largest_residual"],
                                 h1_reproduction=checks["h1"]["largest_residual"],
                                 efficiency_per_horizon=checks["per_horizon"]["largest_residual"]),
                   a1=dict(level={g: dict(zip(labels, sh_l[g])) for g in T.E16_GROUPS},
                           shape={g: dict(zip(labels, sh_s[g])) for g in T.E16_GROUPS},
                           level_all=dict(zip(labels, all_l)), shape_all=dict(zip(labels, all_s)),
                           e14_reference_by_group=e14_groups),
                   a2=a2, clusters=clusters,
                   silhouettes_by_seed={str(s): pb["seeds"][s]["silhouettes"] for s in seeds},
                   cycle_phase=dict(plane=U.LTU_PLANE, with_phase=sum(p is not None for p in phase), without_phase=sum(p is None for p in phase)),
                   readings=readings_for(names), manifest=manifest(), seconds=round(time.time() - t0, 1),
                   finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    _dump(e17 / "summary.json", summary)
    return dict(TA1=ta1, TA2=ta2, seconds=summary["seconds"])


def emb_keys(kept) -> list:
    return [f"{c}|{o}" for c, o in kept]


READINGS = dict(
    trajectories="E16's 252 held-out trajectories (trajectory.npz_trajectories + trajectories + scored), "
                 "seed-mean paths of the fold model whose year holds the first target",
    attributions="read from Results/runs/<Y>/shapley.npz at the trajectory's row of its own fold file (S4); no "
                 "recomputation, so the protocol's attribution cost estimate does not apply",
    origin_level="unrounded __y__ minus shapley y over the finite cells; the network forecasts relative to it",
    h1_reproduction="trivially exact: the h1 value is the same stored array E14 reports; checked anyway",
    shares="pooled shares: sum over trajectories of |group value| over the sum over all nine groups, per group of economies",
    e14_reference="E14's per-horizon shares of all held-out cells (heldout.attribution_shares); E14 has four groups of "
                  "economies, so only its all-economies shares sit beside E17's three groups",
    a2_shares="per trajectory, the share of each input group in the sum of |level value| over the nine groups; "
              "per economy, the mean over its missed and over its covered trajectories",
    a2_effect="the rank-biserial correlation and its bootstrap interval are reported for every group as descriptive "
              "numbers even below 10 paired economies; the test and its p-values are not run there",
    bootstrap_interval="economy bootstrap, 2,000 draws, numpy generator seed 0 shared by the nine groups, sorted draws "
                       "50 and 1949",
    ta1_matrix="supported: some BH-adjusted p below 0.05 whose rank-biserial interval excludes zero; partially "
               "supported: every such group's interval spans zero",
    relabellings="one set of 9,999 economy relabellings (numpy generator seed 0) shared by the five UMAP seeds and B3",
    p_value="(1 + #{AMI_relabelled >= AMI_observed}) / (1 + 9,999)",
    umap="umap-learn 0.6.1, compatibility_layout=True (legacy 0.5.x layout), n_jobs=1 (fixed random_state)",
    kmeans="scikit-learn KMeans, n_init 10, random_state 0, on the layout; ties in mean silhouette go to the smaller count",
    eq6="Eq. 6 as the authors' LocalBiplot code applies it (github.com/UN-GCPDS/Unemployment-Rate-Prediction, "
        "Unsupervised_Approach.ipynb): an affine map (scale, shear, rotation, translation) from the cluster's PCA "
        "scores scaled to [-1, 1] per axis to its UMAP coordinates, fitted here in closed form by least squares (the "
        "general 2x2 linear part and translation); arrows are the PCA loadings V_d times the linear part, drawn from "
        "the cluster's UMAP centroid. As printed, scalar gamma_d, nu_d minimising ||gamma_d B_d + nu_d - B_d|| give "
        "gamma_d = 1, nu_d = 0, so the printed form aligns nothing",
    eq7="relevance = softmax over input groups of sum_k |V_pk ev_k| on the cluster's first two principal components "
        "(ev the explained variances), as the authors' biplot2D computes it; sign-free; leading groups are the three "
        "largest relevances. The authors also min-max scale the inputs before UMAP and PCA; v12 declares unscaled pp, "
        "which is kept",
    trustworthiness="sklearn.manifold.trustworthiness at 8 neighbours on the 16 raw values",
    raw_space="B3: K-means on the 16 raw values with seed 0's count; its relabelling p is reported beside it, deciding nothing",
    cycle_phase="E13's own code (datasets/mixed-panel/explain3.py, LTU plane): four-quarter moving averages, breaks "
                "skipped, within-economy mean and sd of the averages through 2022 (plane(until=2023 Q1)); the pooled "
                "centre is the mean of the standardized points E13's fit uses through 2022; the angle is "
                "counterclockwise with unemployment on the x axis, in degrees; an economy without an E13 plane, or "
                "an origin whose moving average is broken, has no phase",
    tr3="trajectory.tr3_hit(t, per_horizon_intervals(), centred=True): E11's half-width centred on the trajectory (v11)",
    stop_rule="more than one excluded trajectory stops the reading: TA1 inconclusive, Part B not run",
)


def readings_for(names) -> dict:
    """`READINGS` worded for the input groups of one run: as written (nine groups, 16 level and shape values) without
    GDP growth, ten groups and 18 values with it. Country identity is left out of the values."""
    if GDP_ROW[0] not in names:
        return dict(READINGS)
    return {k: v.replace("nine", "ten").replace("16 raw values", "18 raw values") for k, v in READINGS.items()}


def group_count_error(stored, groups) -> str:
    count = "ten" if GDP_ROW[0] in groups else "nine"
    return f"E17_GROUPS: the stored input groups {stored} are not the {count} groups of the protocol"


def _stopped(out: Path, e17: Path, checks: dict, seeds, t0: float, rows=GROUP_ROWS) -> dict:
    """More than one excluded trajectory: the reading stops as an implementation fault."""
    sig = [dict(comparison=f"E17-TA1-{slug}", test=TA1_TEST, statistic=None, p_value=None, p_adjusted=None,
                correction=CORRECTION, effect_size=None, effect_size_name="rank-biserial correlation", ci_low=None,
                ci_high=None, n=None, alpha=ALPHA, hypothesis="TA1", experiment="E17", verdict="inconclusive")
           for _, _, slug in rows]
    sig.append(dict(comparison="E17-TA2-ami", test=TA2_TEST, statistic=None, p_value=None, p_adjusted=None,
                    correction="none", effect_size=None, effect_size_name="adjusted mutual information", ci_low=None,
                    ci_high=None, n=None, alpha=ALPHA, hypothesis="TA2", experiment="E17", verdict="inconclusive"))
    _dump(out / "significance-e17.json", sig)
    reason = f"{len(checks['excluded'])} trajectories broke the efficiency or reproduction rule: the reading stops"
    _dump(e17 / "summary.json", dict(stage="full", experiment="E17", exploratory=True, protocol=PROTOCOL,
                                     trajectories=checks["trajectories"], checks=checks,
                                     verdicts=dict(TA1="inconclusive", TA2="inconclusive"),
                                     verdict_reasons=dict(TA1=reason, TA2=reason), readings=readings_for([g for g, _, _ in rows]),
                                     seconds=round(time.time() - t0, 1)))
    return dict(TA1="inconclusive", TA2="inconclusive", stopped=True)


def _examples(recs: list, lvl: np.ndarray, shp: np.ndarray, labels=LABELS) -> dict:
    """Item (c): the level and shape attributions of the four E10 example economies from origin 2023 Q4."""
    by = {(r["country"], r["origin"]): i for i, r in enumerate(recs)}
    out = {}
    for g, c in H.EXAMPLES.items():
        i = by.get((c, T.EXAMPLE_ORIGIN))
        if i is None:
            continue
        r = recs[i]
        out[c] = dict(group=g, e16_group=r["group"], origin=T.quarter(T.EXAMPLE_ORIGIN), path=r["path"],
                      target=r["y"], empty=r["empty"], origin_level=r["origin_level"],
                      path_level=float(level(r["path"])), path_shape=float(shape(r["path"])),
                      level=dict(zip(labels, lvl[i])), shape=dict(zip(labels, shp[i])))
    return out


# ---------------------------------------------------------------- figures

def draw(out: Path, shares: dict, emb: dict, examples: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from Unemployment_Forecast_Benchmark.ps_figures import apply_style, grouped_bars, heatmap_plot, save_figure
    fig_dir, ill = out / "figures", out / "illustrative"
    fig_dir.mkdir(parents=True, exist_ok=True)

    def save(fig, name, copy=True):
        save_figure(fig, fig_dir / f"{name}.pdf", png_preview=True)
        if copy:
            shutil.copyfile(fig_dir / f"{name}.png", ill / f"{name}.png")
        plt.close(fig)

    groups_in = list(shares["input_groups"])
    short = [SHORT[label] for label in groups_in]
    w, h = apply_style(10, 1.0, aspect=0.95)
    fig, axes = plt.subplots(2, 1, figsize=(w, h), constrained_layout=True, sharex=True)
    for ax, key, name in ((axes[0], "level", "Level share"), (axes[1], "shape", "Shape share")):
        grouped_bars(ax, short, {g: [float(x) for x in shares[key][g]] for g in shares["groups"]})
        ax.set_ylabel(name)
        if ax.get_legend():
            ax.get_legend().remove()
    axes[1].tick_params(axis="x", labelrotation=40)
    for lab in axes[1].get_xticklabels():
        lab.set_horizontalalignment("right")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False)
    save(fig, "e17-shares")

    coords = np.array(emb["coords"])
    w, h = apply_style(10, 1.0, aspect=0.36)
    fig, axes = plt.subplots(1, 3, figsize=(w, h), constrained_layout=True)
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for j, g in enumerate(shares["groups"]):
        m = np.array(emb["group"]) == g
        axes[0].scatter(coords[m, 0], coords[m, 1], s=5, color=colours[j % len(colours)], label=g)
    span = float(np.ptp(coords, axis=0).max())
    for name, b in emb["biplots"].items():
        centre, arrows = np.array(b["centre"]), np.array(b["arrows"])
        lam = np.array(b["ranking"])
        top = np.argsort(-np.abs(lam), kind="stable")[:3]
        scale = 0.18 * span / max(float(np.linalg.norm(arrows[top], axis=1).max()), 1e-12)
        for i in top:
            axes[0].annotate("", xy=centre + scale * arrows[i], xytext=centre,
                             arrowprops=dict(arrowstyle="->", color="0.15", lw=0.6))
        axes[0].text(*(centre - [0, 0.06 * span]), name.split()[-1], fontsize=matplotlib.rcParams["font.size"], ha="center", va="center",
                     color="0.1", fontweight="bold")
    axes[0].set_xlabel("UMAP 1, by group")
    axes[0].set_ylabel("UMAP 2")
    tr3 = np.array(emb["tr3"])
    axes[1].scatter(coords[tr3 == "not applicable", 0], coords[tr3 == "not applicable", 1], s=4, color="0.85",
                    label="Outside Europe")
    axes[1].scatter(coords[tr3 == "covered", 0], coords[tr3 == "covered", 1], s=5, color=colours[4 % len(colours)],
                    label="Covered")
    axes[1].scatter(coords[tr3 == "missed", 0], coords[tr3 == "missed", 1], s=9, color=colours[3 % len(colours)],
                    marker="x", label="Missed")
    axes[1].set_xlabel("UMAP 1, Europe by TR3")
    ph = np.array([np.nan if p is None else p for p in emb["phase_degrees"]])
    nan = ~np.isfinite(ph)
    axes[2].scatter(coords[nan, 0], coords[nan, 1], s=4, color="0.85")
    sc = axes[2].scatter(coords[~nan, 0], coords[~nan, 1], s=5, c=ph[~nan], cmap="twilight", vmin=0, vmax=360)
    cb = fig.colorbar(sc, ax=axes[2], ticks=[0, 90, 180, 270, 360])
    cb.set_label("Cycle phase (degrees)")
    axes[2].set_xlabel("UMAP 1, cycle phase")
    for ax in axes[1:]:
        ax.set_yticklabels([])
    h0, l0 = axes[0].get_legend_handles_labels()
    h1, l1 = axes[1].get_legend_handles_labels()
    fig.legend(h0 + h1[1:], l0 + l1[1:], loc="outside lower center", ncol=5, frameon=False)
    save(fig, "e17-ulbiplot")

    if examples:
        w, h = apply_style(10, 1.0, aspect=0.5)
        fig, axes = plt.subplots(1, 2, figsize=(w, h), constrained_layout=True)
        names = list(examples)
        for ax, key, label in ((axes[0], "level", "Level attribution (pp)"), (axes[1], "shape", "Shape attribution (pp)")):
            M = [[float(examples[c][key][lab]) for c in names] for lab in groups_in]
            heatmap_plot(ax, M, x_labels=names, y_labels=short)
            ax.set_xlabel(label)
        axes[1].set_yticklabels([])
        save(fig, "e17-examples", copy=False)


# ---------------------------------------------------------------- timing probe

def probe(out: Path | None = None, fold: int = H.FOLDS[0], relabellings: int = U.RELABELLINGS) -> dict:
    """Times Part A on the trajectories of one fold (read, checks, shares) and Part B for one UMAP seed with its
    relabelling null, and writes the schema-1 timing record `<out>/e17/timing.json` (out: Results/)."""
    out = H.RESULTS if out is None else Path(out)
    H.load_groups()
    t0 = time.time()
    paths, outcomes = T.npz_trajectories(T.heldout_files())
    trajs = [t for t in T.scored(T.trajectories(paths, outcomes)) if t["fold"] == fold]
    recs = read_attributions(trajs, shapley_files(), T.heldout_files())
    names = recs[0]["names"]
    rows = rows_for(names)
    order = [names.index(g) for g, _, _ in rows]
    phi = np.stack([r["phi"] for r in recs])[:, order]
    efficiency_residuals(phi, np.stack([r["empty"] for r in recs]), np.array([r["origin_level"] for r in recs]),
                         np.stack([r["path"] for r in recs]))
    h1_reproduction(recs, shapley_files())
    abs_shares(level(phi), [r["group"] for r in recs], T.E16_GROUPS)
    t1 = time.time()
    X, fnames = U.features(level(phi), shape(phi), tuple(label for _, label, _ in rows))
    econs = sorted({r["country"] for r in recs})
    point_econ = np.array([econs.index(r["country"]) for r in recs])
    econ_groups = np.array([T.E16_GROUPS.index(T.group_of(c)) for c in econs])
    U.part_b(X, fnames, point_econ, econ_groups, seeds=(0,), relabellings=relabellings)
    t2 = time.time()
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    record = {"schema": 1,
              "measurements": [{"measuredAt": now, "host": "local", "device": "cpu", "arm": "e17-part-a",
                                "unit": "epoch", "secondsPerUnit": round(max(t1 - t0, 1e-4), 4), "unitsMeasured": 1},
                               {"measuredAt": now, "host": "local", "device": "cpu", "arm": "e17-part-b",
                                "unit": "epoch", "secondsPerUnit": round(max(t2 - t1, 1e-4), 4), "unitsMeasured": 1}],
              "scales": {"poc": {"arms": 2, "folds": 1, "seeds": 1, "epochs": 1},
                         "full": {"arms": 2, "folds": 3, "seeds": 5, "epochs": 1}}}
    (out / "e17").mkdir(parents=True, exist_ok=True)
    (out / "e17" / "timing.json").write_text(json.dumps(record, indent=1) + "\n")
    est = (t1 - t0) * len(H.FOLDS) + (t2 - t1) * (len(U.SEEDS) + 1)
    return dict(record=record, fold=fold, trajectories=len(recs), part_a_seconds=round(t1 - t0, 2),
                part_b_seconds_one_seed=round(t2 - t1, 2), device_name=platform.processor() or platform.machine(),
                estimate_seconds=dict(low=round(0.8 * est, 1), high=round(1.2 * est, 1),
                                      method="Part A x 3 folds + Part B x (5 seeds + B3), +-20%"))


def main(argv=None):
    a = argparse.ArgumentParser(prog="attribution")
    sub = a.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--out", type=Path)
    p.add_argument("--fold", type=int, default=H.FOLDS[0], choices=H.FOLDS)
    p = sub.add_parser("report")
    p.add_argument("--out", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=list(U.SEEDS))
    p.add_argument("--relabellings", type=int, default=U.RELABELLINGS)
    p.add_argument("--draws", type=int, default=BOOT_DRAWS)
    p.add_argument("--no-figures", action="store_true")
    o = a.parse_args(argv)
    if o.cmd == "probe":
        print(json.dumps(probe(o.out, o.fold), indent=1))
    else:
        print(json.dumps(report(o.out, tuple(o.seeds), o.relabellings, o.draws, not o.no_figures), indent=1))


if __name__ == "__main__":
    main()
