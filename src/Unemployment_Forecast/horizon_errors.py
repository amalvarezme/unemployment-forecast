"""Errors by horizon of the nine forecasters of E26, and the contrasts of E10 with one fit per origin.

`horizons.csv`: MAE, RMSE and MASE on each forecaster's own cells, in the design of E10, where the fold of the target's
year issues the forecast. Beyond one quarter that fold may have been fitted on targets dated after the origin (never on
the target itself or a later quarter). `origin_fit.csv` therefore repeats the seven contrasts of E10 on the whole paths,
whose model is fitted before the first target of the origin, beside the E10 design on the same cells. Post hoc.

Usage: python -m Unemployment_Forecast.horizon_errors
"""
from __future__ import annotations

import numpy as np

from . import comparison as C
from . import heldout as H
from . import trajectory as T

COUNTRY_RIDGE = "pooled ridge"
CONTRASTS = (("Local linear", 3), ("Local linear", 4), (COUNTRY_RIDGE, 3), (COUNTRY_RIDGE, 4), ("Ridge", 3), ("Ridge", 4),
             ("LSTNet", 1))


def cells() -> dict:
    """{forecaster: {(country, origin, h): (forecast, outcome)}}."""
    out = {C.PSANH: H.forecasts("predictions.csv", "final")}
    out.update({name: H.forecasts("comparators.csv", model) for model, name in C.STORED.items()})
    for year in H.FOLDS:
        pred, y = C.new_forecasts(year)
        for m, d in pred.items():
            out.setdefault(m, {}).update({(c, o, h): (f, y[c, o, h]) for (c, o), by in d.items() for h, f in by.items()
                                          if (c, o, h) in y})
    return {m: out[m] for m in C.ORDER}


def upper(diff: dict, unit: int) -> float:
    """One-sided 95% upper bound of the mean difference, resampling economies (0) or origins (1) whole."""
    s, n = {}, {}
    for k, x in diff.items():
        s[k[unit]], n[k[unit]] = s.get(k[unit], 0) + x, n.get(k[unit], 0) + 1
    s, n = np.array([s[u] for u in sorted(s)]), np.array([n[u] for u in sorted(n)])
    draw = np.random.default_rng(0).integers(0, len(s), (C.DRAWS, len(s)))
    return float(np.quantile(s[draw].sum(1) / n[draw].sum(1), .95))


def origin_fit() -> list:
    P, y = C.paths()
    P[COUNTRY_RIDGE] = {k: v for k, v in T.comparator_paths(T.records())[COUNTRY_RIDGE].items() if k in y}
    grid = cells()
    grid[COUNTRY_RIDGE] = {k: v for k, v in H.forecasts("comparators.csv", COUNTRY_RIDGE).items()}
    rows = []
    for m, h in CONTRASTS:
        ks = [k for k in y if k in P[m]]
        clean = {k: abs(P[C.PSANH][k][h - 1] - y[k][h - 1]) - abs(P[m][k][h - 1] - y[k][h - 1]) for k in ks}
        fold = [abs(np.subtract(*grid[C.PSANH][(*k, h)])) - abs(np.subtract(*grid[m][(*k, h)])) for k in ks]
        rows.append(dict(comparator=m, h=h, cells=len(ks), origin_fit=float(np.mean(list(clean.values()))),
                         quarter_upper=upper(clean, 1), economy_upper=upper(clean, 0), target_fold_same_cells=float(np.mean(fold))))
    H.write_csv(H.RESULTS / "e26" / "origin_fit.csv", rows)
    return rows


def main() -> list:
    scale, rows = H.mase_scales(), []
    for m, d in cells().items():
        for h in (1, 2, 3, 4):
            e = np.array([abs(f - y) for (c, o, k), (f, y) in d.items() if k == h])
            s = np.array([scale[c] for (c, o, k) in d if k == h])
            rows.append(dict(forecaster=m, h=h, cells=len(e), mae=float(e.mean()), rmse=float(np.sqrt((e ** 2).mean())),
                             mase=float((e / s).mean())))
    H.write_csv(H.RESULTS / "e26" / "horizons.csv", rows)
    return rows


if __name__ == "__main__":
    for r in main():
        print(r["forecaster"], r["h"], r["cells"], *(f"{r[k]:.3f}" for k in ("mae", "rmse", "mase")))
    for r in origin_fit():
        print(r["comparator"], r["h"], r["cells"], *(f"{r[k]:+.3f}" for k in list(r)[3:]))
