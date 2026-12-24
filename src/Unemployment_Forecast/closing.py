"""Three checks asked for by the final judge once the results were known; they change no model, weight or threshold.

  ratios    deletion ratios of the reported network alone, and of pooled LSTNet, the ridge and gradient boosting averaged
            with the same SARIMA as PSANH, so that the four averages are compared on equal terms;
  start     data start minus zero start of the seasonal levels with the folds of 2020 and 2021, which E32 left out;
  economy   the paired tests of the comparison without Montenegro, whose 2023 rates repeat one value in the source;
  baseline  size of the change that PSANH forecasts with every group missing, which no group receives in the attribution.

Usage: python -m Unemployment_Forecast.closing fold YEAR | report      (`matched zero YEAR` first for 2020 and 2021)
"""
from __future__ import annotations

import itertools
import json
import sys

import numpy as np
from scipy import stats

from . import by_economy as E
from . import combined as B
from . import comparison as C
from . import deletion as X
from . import families as F
from . import family_attribution as A
from . import heldout as H
from . import matched as M
from . import readings as R

OUT = H.RESULTS / "e32"
NETWORK, BOOSTING = "Network of PSANH", "Gradient boosting"
RIVALS, LEFT = ("LSTNet", "Ridge", BOOSTING), {"MNE", "MKD"}
SEEDS = {"PSANH": (801, 802, 803), NETWORK: (801, 802, 803), "LSTNet": (801, 802, 803), "Ridge": (0,), BOOSTING: (0,)}
ELEVEN, MONTENEGRO, NORTH_MACEDONIA = tuple(range(2012, 2023)), "MNE", "MKD"


def average(change: np.ndarray, seasonal: np.ndarray, has: np.ndarray) -> np.ndarray:
    """Equal-weight average with the seasonal model where it gives a forecast, the change alone elsewhere."""
    return np.where(has[:, None], (change + seasonal) / 2, change)


def changes(v: dict, n_g: int) -> dict:
    """{(view, k): [n, 2]} change when the k groups ranked first are masked, and its mean over the other choices."""
    phi, out = X.shapley_from_values(v, n_g), {}
    for k in A.SIZES:
        top, other = X.deletion({S: x[:, :1] for S, x in v.items()}, phi[:, :, :1], k)
        out["h1", k] = np.stack([top[:, 0], other[:, 0]], 1)
        out["path", k] = np.stack(A.path_deletion(v, phi, k), 1)
    return out


def fold(year: int) -> dict:
    ns, d, s = M.prepared(year)
    ev, f, names = s["ev"], B.load(year), list(ns.ph.NAMES)
    keys, base, n_g = [d["keys"][k] for k in ev], d["base"][ev][:, None], len(names)
    assert [(c, int(o)) for c, o in keys] == f["keys"]
    own, work, full, panel = names.index(B.OWN), names.index(B.WORK), tuple(range(n_g)), ns.m.load()
    sarima = [B.sarima_values(F.country_series(panel, *k), k[1]) for k in keys]
    has = np.array([v is not None for v in sarima])
    part = {S: np.array([v[S] if v is not None else np.zeros(4) for v in sarima]) for S in itertools.product((False, True), repeat=2)}
    data = {S: A.masked(ns, d, ev, set(S)) for r in range(n_g + 1) for S in itertools.combinations(full, r)}
    models = {(NETWORK, seed): B.network(ns, d, s, B.NETWORK, seed) for seed in ns.m.SEEDS} | B.comparator_models(ns, d, s)
    trees = F.fit_boosting(ns, d, s["tr"], s["y_tr"], s["stats"])
    models[BOOSTING, 0] = lambda q: F.predict_boosting(ns, q, ev, s["stats"], trees)
    res, worst = {}, {}
    for (name, seed), model in models.items():
        v = {S: model(q) for S, q in data.items()}
        mixed = {S: average(x, part[own in S, work in S], has) for S, x in v.items()}
        if name == NETWORK:
            worst[f"{name}|{seed}"] = float(np.abs(v[full] + base - f["z"][f"network|{seed}"]).max())
            again = changes(mixed, n_g)
            worst[f"PSANH|{seed}"] = max(float(np.abs(x - f["z"][f"{view}|{seed}|{k}"]).max()) for (view, k), x in again.items())
        elif name != BOOSTING:
            worst[f"{name}|{seed}"] = float(np.abs(v[full] + base - f["z"][f"{name}|{seed}"]).max())
        for (view, k), x in changes(v if name == NETWORK else mixed, n_g).items():
            res[f"{view}|{name}|{seed}|{k}"] = x
    assert max(worst.values()) <= M.TOLERANCE, worst
    (OUT / "closing").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "closing" / f"{year}.npz", **res)
    return dict(year=year, deviation=worst)


def by_economy(x: np.ndarray, on: np.ndarray, label: np.ndarray, group: list) -> dict:
    return {c: float(np.divide(*x[on & (label == c)].mean(0))) for c in group}


def paired(own: dict, others: dict) -> list:
    """Wilcoxon tests on the logarithms of the ratios over economies, with Holm's correction over the rivals."""
    tests = []
    for name, other in others.items():
        x = np.array([np.log(own[c] / other[c]) for c in own])
        tests.append(dict(against=name, higher=int((x > 0).sum()), wilcoxon=float(stats.wilcoxon(x).pvalue)))
    C.holm(tests, "wilcoxon")
    return tests


def ratio_reading(folds: list) -> dict:
    label, group = np.array([k[0] for f in folds for k in f["keys"]]), sorted(dict(R.groups()))
    files, out = [np.load(OUT / "closing" / f"{y}.npz") for y in H.FOLDS], {}

    def pair(name, view, k):
        if name == "PSANH":
            return E.deletion(name, view, k, folds)
        return np.concatenate([np.mean([z[f"{view}|{name}|{s}|{k}"] for s in SEEDS[name]], 0) for z in files])

    for view in E.VIEWS:
        on, first = E.scored(view, folds), {}
        out[view] = dict(panel={}, without_north_macedonia={})
        for name in SEEDS:
            for part, r in (("panel", on), ("without_north_macedonia", on & (label != NORTH_MACEDONIA))):
                out[view][part][name] = {k: E.ratio(pair(name, view, k)[r], label[r]) for k in A.SIZES}
            x = pair(name, view, 1)
            first[name] = by_economy(x, on, label, group)
        assert LEFT <= set(label)
        alone = {n: by_economy(E.deletion(n, view, 1, folds), on, label, group) for n in RIVALS}
        columns = {NETWORK: first[NETWORK], **alone}
        out[view]["economies"] = columns
        out[view]["highest"] = {n: [c for c in group if max(columns, key=lambda q: columns[q][c]) == n] for n in columns}
        out[view]["averages"] = paired(first["PSANH"], {n: first[n] for n in RIVALS})
        out[view]["without_average"] = paired(first[NETWORK], alone)
    return out


def agreement(folds: list) -> dict:
    """Mean cosine between the attributions of one forecast under two seeds, for pooled LSTNet averaged with SARIMA. The
    seasonal half is the attribution of PSANH minus half that of its network, which Shapley values allow by linearity."""
    panel, out = H.pipeline(B.F.cutoff_of(H.FOLDS[-1])).m.load(), {}
    names = [str(g) for g in folds[0]["z"]["groups"]]
    own, work, phi = names.index(B.OWN), names.index(B.WORK), {s: [] for s in SEEDS["LSTNet"]}
    for year, f in zip(H.FOLDS, folds):
        z, half, has = np.load(OUT / "attribution" / f"{year}.npz"), np.zeros((len(f["keys"]), len(names), 4)), []
        for i, k in enumerate(f["keys"]):
            v = B.sarima_values(B.F.country_series(panel, *k), k[1])
            has.append(v is not None)
            if v is not None:
                half[i, own] = ((v[True, False] - v[False, False]) + (v[True, True] - v[False, True])) / 4
                half[i, work] = ((v[False, True] - v[False, False]) + (v[True, True] - v[True, False])) / 4
        for s in phi:
            x = z[f"phi|LSTNet|{s}"]
            phi[s].append(np.where(np.array(has)[:, None, None], x / 2 + half, x))
    phi = {s: np.concatenate(x) for s, x in phi.items()}
    for view, hs in E.VIEWS.items():
        on = E.scored(view, folds)
        flat = [x[on][:, :, :hs].reshape(on.sum(), -1) for x in phi.values()]
        out[view] = float(np.mean([((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)).mean() for a, b in itertools.combinations(flat, 2)]))
    return out


def baseline_values(level: np.ndarray, last: np.ndarray, phi: np.ndarray) -> tuple:
    """Forecast change [n, 4] and the part of it that no group receives: the change minus the sum of the group values."""
    change = level - last[:, None]
    return change, change - phi.sum(1)


def baseline_reading(folds: list) -> dict:
    """Mean absolute baseline and forecast change of PSANH by horizon on the scored cells, seeds averaged."""
    rows = []
    for year, f in zip(H.FOLDS, folds):
        _, d, s = M.prepared(year)
        keys = [(str(c), int(o)) for c, o in (d["keys"][k] for k in s["ev"])]
        assert keys == f["keys"]
        rows.append([baseline_values(f["z"][f"combined|{q}"], d["base"][s["ev"]], f["z"][f"phi|{q}"]) for q in SEEDS["PSANH"]])
    change, rest = (np.concatenate([np.mean([x[i] for x in r], 0) for r in rows]) for i in (0, 1))
    seen = np.isfinite(np.concatenate([f["y"] for f in folds]))
    label = np.array([k[0] for f in folds for k in f["keys"]])
    size = lambda x: [float(np.abs(x[seen[:, h], h]).mean()) for h in range(4)]
    path = E.scored("path", folds)
    return dict(cells=seen.sum(0).tolist(), baseline=size(rest), change=size(change),
                path=dict(baseline=float(np.abs(rest[path]).mean()), change=float(np.abs(change[path]).mean())),
                economies={c: [float(np.abs(x[(label == c) & seen[:, 0], 0]).mean()) for x in (rest, change)] for c in sorted(set(label))})


def economy_reading(folds: list) -> dict:
    out = {}
    for view, d in M.view_errors(folds).items():
        cut = {m: {k: e for k, e in by.items() if k[0] != MONTENEGRO} for m, by in d.items()}
        tests = [dict(forecaster=m, **C.paired(cut["PSANH"], cut[m])) for m in cut if m != "PSANH"]
        C.holm(tests, "wilcoxon")
        assert len(cut["PSANH"]) < len(d["PSANH"])
        out[view] = dict(error=float(np.mean(list(cut["PSANH"].values()))), n=len(cut["PSANH"]), tests=tests)
    return out


def report() -> dict:
    folds = [B.load(y) for y in H.FOLDS]
    out = dict(declared=False, note=" ".join(__doc__.split("\n\n")[0].split()), git=H.git_state(), ratios=ratio_reading(folds),
               seeds_of_averaged_lstnet=agreement(folds),
               start={"2012 to 2022": M.start_reading(ELEVEN), "without 2020 and 2021": M.start_reading(M.DEVELOPMENT),
                      "2020 and 2021": M.start_reading((2020, 2021))},
               without_montenegro=economy_reading(folds), baseline=baseline_reading(folds))
    (OUT / "closing.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    if sys.argv[1:2] == ["fold"] and len(sys.argv) == 3:
        print(json.dumps(fold(int(sys.argv[2]))))
    elif sys.argv[1:] == ["report"]:
        report()
    else:
        raise SystemExit(__doc__)
