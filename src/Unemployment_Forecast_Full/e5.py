"""E5 at full scale: sharp identification before interpretation (protocol v04).

On top of the pilot's fixture benchmark (every generated box at full scale) this
adds what v04 declares and the pilot omitted:

* published masks: "Benchmark the first eligible case by ISO and date for every
  distinct mask, plus every disagreement" -- every distinct pre-2015 template
  applied to every primary window's disclosed table (and the genuine partial
  releases themselves), each scored against the exact rational oracle;
* the two shortcut controls: "holding the total at its endpoints" and
  "optimizing each ratio before taking the minimum";
* signed outer-minus-sharp widths and the strict improvement on the shared-mass
  (competing edges) fixture;
* the separate Colombian stock problem: "compare the analytic range with
  exhaustive small-table enumeration; do not import the row-only theorem into a
  problem with known destination totals". The analytic range is the stock-only
  limit of `datasets/ia-hln-v4/JOINT.md` ("No strict direction from stocks
  alone"), checked on every five-unit table and on the Colombian adjacent-month
  margins scaled to small integer tables.
"""
from __future__ import annotations

from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize_scalar

from Unemployment_Forecast import bottleneck, joint, monthly, releases
from Unemployment_Forecast_Benchmark import experiments, fixtures

from Unemployment_Forecast_Full import manifest, strata

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v04.md",
    "sections": ["E5"],
    "experiments": ["E5"],
    "invariants": ["stock_range_matches_exhaustive_enumeration", "endpoint_total_shortcut_misses_the_interior_total",
                   "ratio_first_shortcut_contains_the_sharp_interval"],
}

TOLERANCE = 1e-9
#: Integer units the Colombian adjacent-month shares are scaled to for exhaustive enumeration.
STOCK_UNITS = 24
_EDGES = ((0, 1), (1, 2), (2, 0))


# ------------------------------------------------------------------------------- shortcut controls
def endpoint_total(visible, lower, upper, totals):
    """Shortcut 1: hold the total at each endpoint, take the union of the two sharp intervals."""
    totals = np.asarray(totals, dtype=float)
    ends = [bottleneck.interval(visible, lower, upper, np.column_stack((totals[:, j], totals[:, j]))) for j in (0, 1)]
    feasible = ends[0][2] | ends[1][2]
    low = np.min([np.where(f, lo, np.inf) for lo, _, f in ends], axis=0)
    high = np.max([np.where(f, hi, -np.inf) for _, hi, f in ends], axis=0)
    return np.where(feasible, low, 0.), np.where(feasible, high, 0.), feasible


def _edge_ratio(visible, lower, upper, totals, edge, sense):
    """Extreme of one net edge over the total, by Charnes-Cooper scaling (y = F s, s = 1 / T)."""
    a_eq, b_eq = [np.r_[np.ones(9), 0.]], [1.]
    for i, j in product(range(3), repeat=2):
        if np.isfinite(visible[i, j]):
            row = np.zeros(10)
            row[3 * i + j], row[9] = 1., -visible[i, j]
            a_eq.append(row)
            b_eq.append(0.)
    a_ub, b_ub = [], []
    for i in range(3):
        row = np.zeros(10)
        row[3 * i:3 * i + 3] = 1.
        a_ub += [np.r_[-row[:9], lower[i]], np.r_[row[:9], -upper[i]]]
        b_ub += [0., 0.]
    c = np.zeros(10)
    i, j = _EDGES[edge]
    c[3 * i + j], c[3 * j + i] = -sense, sense
    bounds = [(0, None)] * 9 + [(1 / totals[1], 1 / totals[0])]
    result = linprog(c, A_ub=np.array(a_ub), b_ub=b_ub, A_eq=np.array(a_eq), b_eq=b_eq, bounds=bounds,
                     method="highs")
    return (-sense * result.fun * 100) if result.status == 0 else None


def ratio_first(visible, lower, upper, totals):
    """Shortcut 2: optimise each edge's ratio separately, then apply the circulation's min/max."""
    visible, lower, upper, totals = (np.asarray(x, dtype=float) for x in (visible, lower, upper, totals))
    low, high, feasible = np.zeros(len(visible)), np.zeros(len(visible)), np.zeros(len(visible), dtype=bool)
    for n in range(len(visible)):
        if totals[n, 0] <= 0 or totals[n, 0] > totals[n, 1]:
            continue
        top = [_edge_ratio(visible[n], lower[n], upper[n], totals[n], e, 1) for e in range(3)]
        bottom = [_edge_ratio(visible[n], lower[n], upper[n], totals[n], e, -1) for e in range(3)]
        if any(v is None for v in top + bottom):
            continue
        feasible[n] = True
        high[n] = max(0, min(top)) + min(0, max(top))
        low[n] = max(0, min(bottom)) + min(0, max(bottom))
    return low, high, feasible


# ------------------------------------------------------------------------------- Colombian stock problem
def stock_range(r, c):
    """Exact range of the circulation k (mass units) given origin rows `r` and destination columns `c`.

    JOINT.md: with d = r - c and v = (0, d_U, -d_E), the sharp positive limit is
    max(0, min(r - v) + min(v)); swapping r and c gives the negative magnitude.
    """
    def positive(r, c):
        r, c = [Fraction(x) for x in r], [Fraction(x) for x in c]
        v = (Fraction(0), r[1] - c[1], -(r[0] - c[0]))
        return max(Fraction(0), min(ri - vi for ri, vi in zip(r, v)) + min(v))
    return -positive(c, r), positive(r, c)


def enumerated_range(r, c):
    """The same range by exhaustive enumeration of every nonnegative integer table with these margins."""
    r, c = [int(x) for x in r], [int(x) for x in c]
    if sum(r) != sum(c):
        raise ValueError("margins must share a total")
    grid = np.array(list(product(*(range(min(r[i], c[j]) + 1) for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))))))
    if not len(grid):
        return Fraction(0), Fraction(0)
    f = np.zeros((len(grid), 3, 3), dtype=np.int64)
    f[:, 0, 0], f[:, 0, 1], f[:, 1, 0], f[:, 1, 1] = grid.T
    f[:, 0, 2] = r[0] - f[:, 0, 0] - f[:, 0, 1]
    f[:, 1, 2] = r[1] - f[:, 1, 0] - f[:, 1, 1]
    for j in range(3):
        f[:, 2, j] = c[j] - f[:, 0, j] - f[:, 1, j]
    f = f[(f >= 0).all((1, 2)) & (f[:, 2].sum(1) == r[2])]
    nets = np.stack([f[:, i, j] - f[:, j, i] for i, j in _EDGES], 1)
    k = np.maximum(0, nets.min(1)) + np.minimum(0, nets.max(1))
    return Fraction(int(k.min())), Fraction(int(k.max()))


def integer_shares(shares, units=STOCK_UNITS):
    """Largest-remainder rounding of three nonnegative shares to `units` integers."""
    raw = np.asarray(shares, dtype=float) / np.sum(shares) * units
    base = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - base), kind="stable")[:units - base.sum()]:
        base[i] += 1
    return tuple(int(x) for x in base)


def colombia_stocks(z, months, units=STOCK_UNITS):
    """Adjacent-month E/U/I margins of the Colombian triplets, scaled to small integer tables."""
    rows = []
    for m in months:
        if m - 1 not in z:
            continue
        r, c = (integer_shares([p_e_u[1], p_e_u[0] - p_e_u[1], 100 - p_e_u[0]], units)
                for p_e_u in (z[m - 1][0], z[m][0]))
        analytic, counted = stock_range(r, c), enumerated_range(r, c)
        rows.append(dict(origin=monthly.month_label(m - 1), destination=monthly.month_label(m), units=units,
                         rows=list(r), columns=list(c), analytic_low_pp=float(100 * analytic[0] / units),
                         analytic_high_pp=float(100 * analytic[1] / units),
                         enumerated_low_pp=float(100 * counted[0] / units),
                         enumerated_high_pp=float(100 * counted[1] / units), agree=analytic == counted))
    return rows


# ------------------------------------------------------------------------------- published masks
def published_cases(clean, partial, band):
    """Every distinct template on every primary window's disclosed table, and each genuine partial release."""
    parts = releases.windows(clean, partial)
    bank = releases.bank(partial)
    distinct = {}
    for i, mask in enumerate(bank):
        distinct.setdefault(mask.tobytes(), i)
    cases = []
    keys = sorted(parts["test"])
    if keys:
        h, v, _ = releases.examples(clean, partial, keys)
        low, high, total = joint.limits(h[:, -1], band)
        for mask_id in sorted(distinct.values()):
            shown = releases.mask_release(v, np.broadcast_to(bank[mask_id], v.shape))
            for n, (country, q) in enumerate(keys):
                cases.append(dict(name=f"{country} {strata.quarter_label(q)} mask {mask_id}", key=[country, q],
                                  mask=mask_id, stratum="primary", visible=shown[n], lower=low[n], upper=high[n],
                                  totals=total[n]))
    natural = sorted(parts["natural"])
    if natural:
        h, v, _ = releases.examples(clean, partial, natural)
        low, high, total = joint.limits(h[:, -1], band)
        for n, (country, q) in enumerate(natural):
            cases.append(dict(name=f"{country} {strata.quarter_label(q)} published", key=[country, q], mask=None,
                              stratum="natural", visible=v[n], lower=low[n], upper=high[n], totals=total[n]))
    return cases, len(distinct)


# ------------------------------------------------------------------------------- illustration
def envelope(case, points=101):
    """Raw material of the declared E5 plot: the sharp interval at each fixed total over [T-, T+].

    The lower (upper) envelope is the minimum (maximum) over the grid; the
    optimizer is the total that attains it. The interval is a set, never a
    probability band.
    """
    visible, lower, upper, totals = (np.asarray(case[k], dtype=float) for k in ("visible", "lower", "upper", "totals"))

    def at(total, side):
        low, high, ok = bottleneck.interval(visible[None], lower[None], upper[None], np.array([[total, total]]))
        if not np.asarray(ok)[0]:
            return np.inf
        return float(np.asarray(low)[0]) if side == 0 else -float(np.asarray(high)[0])

    grid = np.linspace(totals[0], totals[1], points)
    if totals[1] > totals[0]:   # the optimizers themselves, so an interior extremum is on the curve
        extra = [minimize_scalar(at, bounds=tuple(totals), args=(side,), method="bounded",
                                 options=dict(xatol=1e-10)).x for side in (0, 1)]
        grid = np.unique(np.r_[grid, extra])
    n = len(grid)
    low, high, ok = bottleneck.interval(np.repeat(visible[None], n, 0), np.repeat(lower[None], n, 0),
                                        np.repeat(upper[None], n, 0), np.column_stack((grid, grid)))
    sharp = bottleneck.interval(visible[None], lower[None], upper[None], totals[None])
    outer = bottleneck.outer_interval(visible[None], lower[None], upper[None], totals[None])
    shortcut = endpoint_total(visible[None], lower[None], upper[None], totals[None])
    feasible = np.asarray(ok, dtype=bool)
    pick = lambda values, f: float(grid[feasible][f(np.asarray(values)[feasible])]) if feasible.any() else None
    return dict(case=case["name"], totals=grid.tolist(), low=np.where(feasible, low, np.nan).tolist(),
                high=np.where(feasible, high, np.nan).tolist(), feasible=feasible.tolist(),
                sharp=[float(np.asarray(sharp[0])[0]), float(np.asarray(sharp[1])[0])],
                outer=[float(np.asarray(outer[0])[0]), float(np.asarray(outer[1])[0])],
                endpoint_total=[float(shortcut[0][0]), float(shortcut[1][0])],
                lower_optimizer=pick(low, np.argmin), upper_optimizer=pick(high, np.argmax),
                visible=np.where(np.isnan(visible), None, visible).tolist(), lower=lower.tolist(),
                upper=upper.tolist(), total_range=totals.tolist())


def _shortcuts(cases):
    args = fixtures.stack(cases)
    lo, hi, feasible = bottleneck.interval(*args)
    e_lo, e_hi, e_ok = endpoint_total(*args)
    r_lo, r_hi, r_ok = ratio_first(*args)
    out = []
    for n in range(len(cases)):
        out.append(dict(endpoint_total_low=float(e_lo[n]), endpoint_total_high=float(e_hi[n]),
                        endpoint_total_misses=bool(feasible[n] and (e_lo[n] > lo[n] + TOLERANCE
                                                                     or e_hi[n] < hi[n] - TOLERANCE)),
                        ratio_first_low=float(r_lo[n]), ratio_first_high=float(r_hi[n]),
                        ratio_first_contains=bool(not feasible[n] or (r_lo[n] <= lo[n] + 1e-7
                                                                       and r_hi[n] >= hi[n] - 1e-7)),
                        ratio_first_excess_width=float((r_hi[n] - r_lo[n]) - (hi[n] - lo[n])) if feasible[n] else 0.))
    return out


def _rows(cases):
    rows = []
    for case, extra in zip(cases, _shortcuts(cases)):
        row = experiments.score_case(case)
        row.update(extra, signed_outer_minus_sharp=row["outer_width"] - row["joint_width"])
        for key in ("key", "mask", "stratum"):
            if key in case:
                row[key] = case[key]
        rows.append(row)
    return rows


def run(out, scale=None, source=None, raw=None):
    """Compute E5 at `scale` (the protocol's by default) and write its records under `out`."""
    out = Path(out)
    scale = {**experiments.FULL, **(scale or {})}
    record = manifest.Run("E5", out, scale)
    source = Path(source or releases.SOURCE)
    record.inputs(releases=source)
    # Fixtures: every generated box at full scale, in the frozen order (the pilot's own selection).
    cases, digest = fixtures.e5_cases()
    keep = [c for c in cases if not c["name"].startswith("seed")]
    for seed in fixtures.GENERATOR_SEEDS:
        mine = [c for c in cases if c["name"].startswith(f"seed{seed}-")]
        for kind in sorted({c["name"].split("-")[1] for c in mine}):
            keep += [c for c in mine if c["name"].split("-")[1] == kind][:scale["per_seed"]]
    fixture_rows = _rows(keep)
    shared = next(r for r in fixture_rows if r["case"] == "competing_edges")
    # Published masks on the real linked tables.
    clean, partial = releases.load(source)
    band = joint.calibrate(clean)
    linked = strata.linked(clean, partial, source)
    real, distinct = published_cases(clean, partial, band)
    real_rows = _rows(real)
    first = {}
    for row in real_rows:
        if row["stratum"] == "primary":
            first.setdefault(row["mask"], row)
    disagreements = [r for r in real_rows if r["residual"] > TOLERANCE or r["feasible"] != r["solver_feasible"]]
    table = list(first.values()) + [r for r in real_rows if r["stratum"] == "natural"] + \
        [r for r in disagreements if r not in first.values()]
    # The separate Colombian stock problem, on adjacent months of the national D stratum.
    z = monthly.series(raw)
    national = strata.national(z)
    five = [(r, c) for r, c in product([m for m in product(range(6), repeat=3) if sum(m) == 5], repeat=2)]
    five_agree = all(stock_range(r, c) == enumerated_range(r, c) for r, c in five)
    stock_rows = colombia_stocks(z, national["monthly"])
    worst = max([r["residual"] for r in fixture_rows + real_rows] or [0.])
    summary = dict(
        experiment="E5", scale=scale["label"], cases=len(fixture_rows), checksum=digest,
        max_endpoint_discrepancy_pp=worst,
        false_feasibility=sum(r["feasible"] != r["solver_feasible"] for r in fixture_rows + real_rows),
        outside_outer_box=sum(not r["contained"] for r in fixture_rows + real_rows if r["feasible"]),
        all_certified=all(r["certified"] > 0 for r in fixture_rows + real_rows if r["feasible"]),
        published_cases=len(real_rows), distinct_masks=distinct, published_disagreements=len(disagreements),
        endpoint_total_misses=sum(r["endpoint_total_misses"] for r in fixture_rows + real_rows),
        ratio_first_contains_all=all(r["ratio_first_contains"] for r in fixture_rows + real_rows),
        median_signed_outer_minus_sharp=float(np.median([r["signed_outer_minus_sharp"]
                                                         for r in fixture_rows + real_rows if r["feasible"]])),
        shared_mass_strict_improvement=bool(shared["joint_width"] < shared["outer_width"] - TOLERANCE),
        stock_pairs=len(stock_rows), stock_five_unit_tables=len(five),
        fixture_gate=bool(max([r["residual"] for r in fixture_rows] or [0.]) <= TOLERANCE
                          and not any(r["feasible"] != r["solver_feasible"] for r in fixture_rows)),
        published_gate=bool(not disagreements and all(r["contained"] for r in real_rows if r["feasible"])),
        stock_gate=bool(five_agree and all(r["agree"] for r in stock_rows)))
    # v04 E5: "never exceed the independent outer box beyond tolerance", fixtures and published cases alike.
    summary["outer_box_gate"] = summary["outside_outer_box"] == 0
    summary["gates"] = {k: summary[k] for k in ("fixture_gate", "published_gate", "stock_gate",
                                                "shared_mass_strict_improvement", "outer_box_gate")}
    summary["gate"] = all(summary["gates"].values())
    experiments.publish(out / "tables/cases.json", fixture_rows)
    experiments.publish(out / "tables/published.json", table)
    experiments.publish(out / "runs/published-all.json", real_rows)
    experiments.publish(out / "tables/stocks.json", stock_rows)
    interior = next(c for c in keep if c["name"] == "interior_total")
    first_real = next((c for c in real if c["stratum"] == "primary"), None)
    experiments.publish(out / "illustrative/envelopes.json",
                        [envelope(interior)] + ([envelope(first_real)] if first_real is not None else []))
    strata.record(out, {k: v for k, v in linked.items() if k in ("counts", "excluded", "primary", "natural")},
                  national)
    record.splits({"primary": linked["primary"], "natural": linked["natural"], "monthly": national["monthly"]})
    record.masks(releases.bank(partial))
    record.controls(["exact rational oracle", "outer edgewise box", "total held at its endpoints",
                     "each ratio optimised before the minimum", "exhaustive small-table enumeration"])
    record.abstention("not applicable: E5 certifies intervals, it issues no forecast")
    record.write()
    experiments.publish(out / "summary.json", summary)
    return summary
