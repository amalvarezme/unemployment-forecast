"""E27 (exploratory, protocol v18): exact group Shapley values and the deletion test of the four pooled forecasters
that read every input, in two views: the one-quarter forecast and the whole path of one to four quarters.

PSANH comes from the stored checkpoints; LSTNet, the ridge and gradient boosting are refitted and must reproduce the
stored forecasts. The coalitions mask groups exactly as `posthoc.coalition_value` does.

Usage: python -m Unemployment_Forecast.family_attribution YEAR OUT.npz
"""
from __future__ import annotations

import csv
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import deletion as X
from . import families as F
from . import heldout as H

SIZES = X.SIZES
TOLERANCE = 1e-3
RIDGE = "pooled ridge + country seasonal effects"


def masked(ns, d, ev, keep):
    """The samples with every group outside `keep` marked as missing at the evaluated origins."""
    ph, L = ns.ph, ns.m.L
    x, country = d["x"].copy(), d["country"].copy()
    for i, name in enumerate(ph.NAMES):
        if i in keep:
            continue
        if name == "country identity":
            country[ev] = 0
        else:
            cols = ([len(ph.FEATURES), len(ph.FEATURES) + 1] if name.startswith("regime")
                    else [ph.FEATURES.index(f) for f in ph.GROUPS[name]])
            x[np.ix_(ev, range(L), cols)] = np.nan
    return dict(d, x=x, country=country)


def path_deletion(v, phi, k):
    """`deletion.deletion` for a whole path: groups ranked by their mean absolute value over the four quarters, and the
    change measured as its mean over them. Arrays [n]."""
    n_g = len(phi)
    full = tuple(range(n_g))
    sets = list(itertools.combinations(full, k))
    change = np.stack([np.abs(v[full] - v[tuple(j for j in full if j not in S)]).mean(-1) for S in sets])
    order = np.argsort(-np.abs(phi).mean(-1), axis=0, kind="stable")[:k]
    index = {S: i for i, S in enumerate(sets)}
    pick = np.array([index[tuple(sorted(o))] for o in order.T])
    top = change[pick, np.arange(change.shape[1])]
    return top, (change.sum(0) - top) / (len(sets) - 1)


def forecasters(ns, d, year, ev):
    """{(name, seed): samples -> forecast changes [n, 4]} fitted as in the scored runs."""
    m, sz, ph, ls, t = ns.m, ns.sz, ns.ph, ns.lstnet, ns.torch
    s, y = ns.final.setup(d, year), d["y"]
    tr, itr, iva = s["tr"], s["itr"], s["iva"]
    stats, istats = s["stats"], s["istats"]
    a, out = ph.tensors(d, ev, stats, y), {}
    state = t.load(H.RESULTS / "runs" / str(year) / "checkpoints.pt")
    for seed in m.SEEDS:
        net = ns.arch.ArchNet(a[0].shape[-1], a[1].shape[-1], s["W"], *ns.arch.ARMS[ns.final.ARM])
        net.load_state_dict(state[f"hybrid|{ns.final.ARM}|data|{seed}"])
        net.eval()
        out["PSANH", seed] = lambda q, net=net: net.forward_all(
            *ph.tensors(q, ev, stats, y, q["x"], q["country"])[:7]).detach().numpy().astype(float)
        _, epochs = ls.fit(d, itr, s["y_in"], iva, s["y_iv"], istats, seed, ls.EPOCHS)
        core, _ = ls.fit(d, tr, s["y_tr"], None, None, stats, seed, epochs)
        core.eval()
        out["LSTNet", seed] = lambda q, core=core: core(ls.inputs(q, ev, stats, y)[0]).detach().numpy().astype(float)
    error = lambda l: np.nanmean(np.abs(sz.ridge_seasonal_predict(
        d, iva, istats, sz.ridge_seasonal(d, itr, istats, s["y_in"], l)) - s["y_iv"][iva]))
    W = sz.ridge_seasonal(d, tr, stats, s["y_tr"], min(m.RIDGE, key=error))
    out["Ridge", 0] = lambda q: sz.ridge_seasonal_predict(q, ev, stats, W)
    models = F.fit_boosting(ns, d, tr, s["y_tr"], stats)
    out["Gradient boosting", 0] = lambda q: F.predict_boosting(ns, q, ev, stats, models)
    return out


def stored(year):
    """Stored forecasts of the refitted comparators: {(name, seed, country, origin, h): level}."""
    out = {}
    files = ((H.RESULTS / "runs" / str(year) / "comparators.csv", {"LSTNet (pooled)": "LSTNet", RIDGE: "Ridge"}),
             (H.RESULTS / "e26" / "runs" / str(year) / "predictions.csv", {F.BOOSTING: "Gradient boosting"}))
    for path, names in files:
        for r in csv.DictReader(open(path)):
            if r["model"] in names and r["pred"] != "":
                out[names[r["model"]], int(r["seed"]), r["country"], int(r["origin"]), int(r["h"])] = float(r["pred"])
    return out


def fold(year: int, out: Path) -> dict:
    F.require_protocol(year)
    from . import trajectory as T
    ns = H.pipeline(F.cutoff_of(year))
    ns.torch.set_num_threads(1)
    d = ns.sz.prepare()
    s = ns.final.setup(d, year)
    ev, n_g = s["ev"], len(ns.ph.NAMES)
    keys = [d["keys"][k] for k in ev]
    ok = ~np.isnan(s["y_ev"][ev])
    path = np.array([T.fold_of(o) == year and T.in_window(o) for _, o in keys])
    full, kept = tuple(range(n_g)), stored(year)
    sets = [S for r in range(n_g + 1) for S in itertools.combinations(full, r)]
    data = {S: masked(ns, d, ev, set(S)) for S in sets}
    res, checks = dict(country=np.array([c for c, _ in keys]), origin=np.array([o for _, o in keys]), h1=ok[:, 0], path=path,
                       groups=np.array(ns.ph.NAMES)), {}
    for (name, seed), f in forecasters(ns, d, year, ev).items():
        v = {S: f(q) for S, q in data.items()}
        phi = X.shapley_from_values(v, n_g)
        level = v[full] + d["base"][ev][:, None]
        dev = [abs(level[i, j] - kept[name, seed, c, o, j + 1]) for i, (c, o) in enumerate(keys) for j in range(4)
               if (name, seed, c, o, j + 1) in kept]
        if name == "PSANH":
            dev = [np.abs(level - np.load(H.RESULTS / "runs" / str(year) / "unrounded.npz")[T.hybrid_key(seed)]).max()]
        assert dev and max(dev) <= TOLERANCE, f"{name} {seed} fold {year}: refit deviates by {max(dev, default=None)}"
        checks[name, seed] = max(dev), float(np.abs(phi.sum(0) - (v[full] - v[()])).max())
        res[f"{name}|{seed}|phi"] = np.moveaxis(phi, 0, 1)
        for k in SIZES:
            t1, o1 = X.deletion({S: x[:, :1] for S, x in v.items()}, phi[:, :, :1], k)
            tp, op = path_deletion(v, phi, k)
            res[f"{name}|{seed}|h1|{k}"] = np.stack([t1[:, 0], o1[:, 0]], 1)
            res[f"{name}|{seed}|path|{k}"] = np.stack([tp, op], 1)
    res["checks"] = np.array([[f"{n}|{s_}", a, b] for (n, s_), (a, b) in checks.items()])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **res)
    return checks


if __name__ == "__main__":
    for key, (dev, eff) in fold(int(sys.argv[1]), Path(sys.argv[2])).items():
        print(sys.argv[1], *key, f"deviation {dev:.2e} efficiency residual {eff:.2e}")
