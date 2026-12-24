"""E29 and E30 (exploratory, protocols v19 and v20): the contrasts read with folds cut by the origin, and the combined PSANH.

The combined PSANH is the average, with fixed weight 0.5, of two forecasts: PSANH's network with the pooled ridge in
place of the autoregressive highway (`arch.py`, arm "LSTNet core + ridge"), and the per-country SARIMA iterated to four
quarters; the network alone where SARIMA has no forecast. It was chosen on 2012 to 2018 and not confirmed on 2019 to
2022 (datasets/path-pilot). Every model of fold Y is fitted on targets dated before Y and issues the four quarters of
the origins from the last quarter of Y-1 to the third of Y; the inner choice of epochs and penalty has the same cut.

Usage: python -m Unemployment_Forecast.combined fold YEAR OUT.npz | report
"""
from __future__ import annotations

import contextlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from . import comparison as C
from . import deletion as X
from . import families as F
from . import family_attribution as A
from . import heldout as H
from . import trajectory as T

PROTOCOL_FILE = F.PROTOCOL_FILE.with_name(F.PROTOCOL_FILE.name.replace("-v18", "-v20"))
NETWORK, HIGHWAY = "LSTNet core + ridge", "LSTNet core + highway"
OWN, WORK = "own unemployment history", "participation and employment"
COMBINED = "Combined PSANH"
CONTROLS = ("LSTNet", "Ridge", "Gradient boosting")


def require_protocol(year: int) -> None:
    if year >= F.FIRST_HELDOUT and not Path(PROTOCOL_FILE).exists():
        raise SystemExit(f"V20_GATE: {Path(PROTOCOL_FILE).name} does not exist; the combined PSANH is not scored on "
                         f"{F.FIRST_HELDOUT} or later before it is published")


# ---------------------------------------------------------------- folds cut by the origin

def setup(ns, d, year: int) -> dict:
    m, sz = ns.m, ns.sz
    import covid as cv
    q = np.array([[o + h for h in m.H] for _, o in d["keys"]])
    first = q[:, 0]
    before = lambda y: np.where(q < 4 * y, d["y"], np.nan)
    of = lambda y: np.where((first >= 4 * y) & (first < 4 * y + 4))[0]
    tr, itr = np.where(first < 4 * year)[0], np.where(first < 4 * (year - 1))[0]
    y_tr, y_in, ev, iva = before(year), before(year - 1), of(year), of(year - 1)
    iva = iva[(~np.isnan(y_tr[iva])).any(1)]
    for idx, y, test in ((tr, y_tr, ev), (itr, y_in, iva)):              # nothing fitted is dated after an origin it serves
        assert q[idx][~np.isnan(y[idx])].max() <= first[test].min() - 1
    stats, istats = m.fit_stats(d, tr), m.fit_stats(d, itr)
    Fi, nfe = m.ridge_features(d, itr, istats, sz.KIND)
    Fv, _ = m.ridge_features(d, iva, istats, sz.KIND)
    lam = min(m.RIDGE, key=lambda l: np.nanmean(np.abs(Fv @ m.ridge(Fi, y_in[itr], l, nfe) - y_tr[iva])))
    return dict(tr=tr, itr=itr, iva=iva, ev=ev, y_tr=y_tr, y_in=y_in, stats=stats, istats=istats,
                W=m.ridge(m.ridge_features(d, tr, stats, sz.KIND)[0], y_tr[tr], lam, nfe), Wi=m.ridge(Fi, y_in[itr], lam, nfe),
                cw=cv.weights(d, tr, y_tr, "downweight")[0], icw=cv.weights(d, itr, y_in, "downweight")[0])


@contextlib.contextmanager
def pilot_draws(arch):
    """The pilot's network also built the highway it did not use. Drawing it again leaves the dropout masks as they were
    when the version was chosen; the function trained is the same."""
    original = arch.ArchNet

    class ArchNet(original):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            if self.linear == "ridge":
                arch.t.nn.Linear(arch.ln.HW, len(arch.m.H))
    arch.ArchNet = ArchNet
    try:
        yield
    finally:
        arch.ArchNet = original


def fit_network(ns, d, s, arm, seed, data_start=True):
    with pilot_draws(ns.arch):
        _, epochs = ns.arch.fit(d, s["itr"], s["y_in"], s["iva"], s["y_tr"], s["istats"], seed, s["Wi"], 300, arm, init=data_start, cw=s["icw"])
        net, _ = ns.arch.fit(d, s["tr"], s["y_tr"], None, None, s["stats"], seed, s["W"], epochs, arm, init=data_start, cw=s["cw"])
    net.eval()
    return net


def network(ns, d, s, arm, seed):
    net = fit_network(ns, d, s, arm, seed)
    return lambda q: net.forward_all(*ns.ph.tensors(q, s["ev"], s["stats"], d["y"], q["x"], q["country"])[:7]).detach().numpy().astype(float)


def comparator_models(ns, d, s):
    """The pooled LSTNet and ridge with the inner choice cut by the origin: {(name, seed): samples -> forecast changes}."""
    m, sz, ls, out = ns.m, ns.sz, ns.lstnet, {}
    for seed in m.SEEDS:
        _, epochs = ls.fit(d, s["itr"], s["y_in"], s["iva"], s["y_tr"], s["istats"], seed, ls.EPOCHS)
        net, _ = ls.fit(d, s["tr"], s["y_tr"], None, None, s["stats"], seed, epochs)
        net.eval()
        out["LSTNet", seed] = lambda q, net=net: net(ls.inputs(q, s["ev"], s["stats"], d["y"])[0]).detach().numpy().astype(float)
    error = lambda l: np.nanmean(np.abs(sz.ridge_seasonal_predict(
        d, s["iva"], s["istats"], sz.ridge_seasonal(d, s["itr"], s["istats"], s["y_in"], l)) - s["y_tr"][s["iva"]]))
    W = sz.ridge_seasonal(d, s["tr"], s["stats"], s["y_tr"], min(m.RIDGE, key=error))
    out["Ridge", 0] = lambda q: sz.ridge_seasonal_predict(q, s["ev"], s["stats"], W)
    return out


def comparators(ns, d, s):
    return {k: f(d) for k, f in comparator_models(ns, d, s).items()}


# ---------------------------------------------------------------- SARIMA masked by input group

def sarima_values(series, origin):
    """Forecast change over four quarters with the fitted equations held fixed, for each of the four sets of observed
    inputs {(own history?, participation and employment?): [4]}; a masked series sits at its mean. None: no forecast."""
    equations = []
    path = F.sarima_path(series, origin, trace=equations)
    if not np.isfinite(path).all():
        return None
    start = equations[0]["start"]
    rows = np.array([series[t][0] for t in range(start, origin + 1)])
    out = {}
    for own, work in itertools.product((False, True), repeat=2):
        x = rows[:, :2] if work else np.broadcast_to(rows[:, :2].mean(0), (len(rows), 2))
        u = list(rows[:, 2] if own else np.full(len(rows), rows[:, 2].mean()))
        for e in equations:
            fitted = lambda t: e["level"] + e["coef"][0] + (x[t - F.PERIOD] - e["centre"]) / e["spread"] @ e["coef"][1:]
            n = len(u)
            errors = [u[t] - fitted(t) if t >= F.PERIOD else 0. for t in (n - 1, n - F.PERIOD, n - F.PERIOD - 1)]
            u.append(fitted(n) - e["weights"][1:] @ errors)
        out[own, work] = np.array(u[len(rows):]) - u[len(rows) - 1]
    assert np.abs(out[True, True] + rows[-1, 2] - path).max() < 1e-8 or path.min() <= 0
    return out


# ---------------------------------------------------------------- one fold

def fold(year: int, out: Path, attribute: bool = True) -> dict:
    require_protocol(year)
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    ns = H.pipeline(F.cutoff_of(year))
    ns.torch.set_num_threads(1)
    d, panel = ns.sz.prepare(), ns.m.load()
    s = setup(ns, d, year)
    ev, names = s["ev"], list(ns.ph.NAMES)
    base, keys = d["base"][ev][:, None], [d["keys"][k] for k in ev]
    sarima = [sarima_values(F.country_series(panel, *k), k[1]) for k in keys]
    has = np.array([v is not None for v in sarima])
    part = {S: np.array([v[S] if v is not None else np.zeros(4) for v in sarima]) for S in itertools.product((False, True), repeat=2)}
    res = dict(country=np.array([c for c, _ in keys]), origin=np.array([o for _, o in keys]), y=d["y"][ev] + base, groups=np.array(names),
               sarima=np.where(has[:, None], part[True, True] + base, np.nan))
    for (name, seed), p in comparators(ns, d, s).items():
        res[f"{name}|{seed}"] = p + base
    n_g, own, work = len(names), names.index(OWN), names.index(WORK)
    full = tuple(range(n_g))
    sets = [S for r in range(n_g + 1) for S in itertools.combinations(full, r)] if attribute else [full]
    data = {S: A.masked(ns, d, ev, set(S)) for S in sets}
    residual = 0.
    for seed in ns.m.SEEDS:
        res[f"PSANH|{seed}"] = network(ns, d, s, HIGHWAY, seed)(d) + base
        f = network(ns, d, s, NETWORK, seed)
        net = {S: f(q) for S, q in data.items()}
        v = {S: np.where(has[:, None], (x + part[own in S, work in S]) / 2, x) for S, x in net.items()}
        res[f"network|{seed}"], res[f"combined|{seed}"] = net[full] + base, v[full] + base
        if attribute:
            phi = X.shapley_from_values(v, n_g)
            residual = max(residual, float(np.abs(phi.sum(0) - (v[full] - v[()])).max()))
            res[f"phi|{seed}"] = np.moveaxis(phi, 0, 1)
            for k in A.SIZES:
                t1, o1 = X.deletion({S: x[:, :1] for S, x in v.items()}, phi[:, :, :1], k)
                res[f"h1|{seed}|{k}"] = np.stack([t1[:, 0], o1[:, 0]], 1)
                res[f"path|{seed}|{k}"] = np.stack(A.path_deletion(v, phi, k), 1)
    res["residual"] = residual
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **res)
    return dict(year=year, origins=len(ev), sarima=int(has.sum()), residual=residual)


# ---------------------------------------------------------------- the readings of E30

def load(year: int) -> dict:
    z = np.load(H.RESULTS / "e30" / "folds" / f"{year}.npz")
    keys = [(str(c), int(o)) for c, o in zip(z["country"], z["origin"])]
    levels = {n: np.mean([z[f"{n}|{s}"] for s in T.SEEDS], 0) for n in ("combined", "network", "PSANH", "LSTNet")}
    return dict(z=z, keys=keys, y=z["y"], sarima=z["sarima"], Ridge=z["Ridge|0"], **levels)


def with_sarima(level, sarima):
    return np.where(np.isfinite(sarima).all(1, keepdims=True), (level + sarima) / 2, level)


def errors(folds: list, level) -> dict:
    """{"h1": {(country, origin): error}, "path": the same over the four quarters of E16's origins}."""
    out = dict(h1={}, path={})
    for f in folds:
        e = np.abs(level(f) - f["y"])
        for k, row in zip(f["keys"], e):
            if np.isfinite(row[0]):
                out["h1"][k] = float(row[0])
            if T.in_window(k[1]) and np.isfinite(row).all():
                out["path"][k] = float(row.mean())
    return out


def report() -> dict:
    require_protocol(H.FOLDS[0])
    folds = [load(y) for y in H.FOLDS]
    P, y = C.paths()
    stored = dict(h1=C.one_quarter(), path={m: {k: T.path_mae(f, y[k]) for k, f in d.items()} for m, d in P.items()})
    names = C.RANKED
    ours = errors(folds, lambda f: f["combined"])
    boost = [np.array([[b.get(h, np.nan) for h in (1, 2, 3, 4)] for b in (new.get(k, {}) for k in f["keys"])])
             for f, new in zip(folds, (C.new_forecasts(yr)[0]["Gradient boosting"] for yr in H.FOLDS))]
    for f, b in zip(folds, boost):
        f["Gradient boosting"] = b
    controls = {f"{m} and SARIMA": errors(folds, lambda f, m=m: with_sarima(f[m], f["sarima"])) for m in CONTROLS}
    controls |= {f"{m}, inner choice cut by the origin": errors(folds, lambda f, m=m: f[m]) for m in ("PSANH", "LSTNet", "Ridge")}
    controls |= {"network alone": errors(folds, lambda f: f["network"])}
    out = {}
    for v in ("h1", "path"):
        assert set(ours[v]) == set(stored[v][C.PSANH]), "the combined version covers PSANH's origins"
        tests = [dict(forecaster=m, **C.paired(ours[v], stored[v][m])) for m in (C.PSANH, *[m for m in names if m != C.PSANH])]
        C.holm(tests, "wilcoxon")
        C.holm(tests, "t")
        out[v] = dict(error=float(np.mean(list(ours[v].values()))), n=len(ours[v]), tests=tests,
                      by_seed=[float(np.mean(list(errors(folds, lambda f, s=s: f["z"][f"combined|{s}"])[v].values()))) for s in T.SEEDS],
                      friedman=C.friedman({COMBINED: ours[v], **{m: stored[v][m] for m in names}}),
                      controls={n: C.paired(ours[v], e[v]) for n, e in controls.items()})
        attribution = {}
        select = lambda f, key: f["z"][key][[k in ours[v] for k in f["keys"]]]
        label = np.array([k[0] for f in folds for k in f["keys"] if k in ours[v]])
        size = np.mean([np.abs(np.concatenate([select(f, f"phi|{s}") for f in folds])[:, :, :1 if v == "h1" else 4]).mean(-1) for s in T.SEEDS], 0)
        attribution["share"] = dict(zip(map(str, folds[0]["z"]["groups"]), (100 * size.mean(0) / size.mean(0).sum()).round(2).tolist()))
        for k in A.SIZES:
            t, o = np.mean([np.concatenate([select(f, f"{v}|{s}|{k}") for f in folds]) for s in T.SEEDS], 0).T
            attribution[k] = dict(ratio=float(t.mean() / o.mean()), interval=np.quantile(C.ratio_draws(t, o, label), [.025, .975]).tolist())
        out[v]["attribution"] = attribution
    out["residual"] = max(float(f["z"]["residual"]) for f in folds)
    fresh = load(F.FRESH)
    e = np.abs(fresh["combined"] - fresh["y"])
    mine = {(*k, h): float(e[i, h - 1]) for i, k in enumerate(fresh["keys"]) for h in (1, 2, 3) if np.isfinite(e[i, h - 1])}
    out["fresh"] = {}
    for h in (1, 2, 3):                               # the stored forecasts of these origins, on the same cells
        err = {COMBINED: mine, **C.fresh_errors()}
        keys = set.intersection(*[{k for k in err[m] if k[2] == h} for m in (COMBINED, *names)])
        out["fresh"][h] = dict(n=len(keys), of=sum(k[2] == h for k in mine),
                               error={m: float(np.mean([err[m][k] for k in keys])) for m in (COMBINED, *names)})
    folder = H.RESULTS / "e30"
    (folder / "summary.json").write_text(json.dumps(dict(protocol=PROTOCOL_FILE.name, protocol_sha256=H.sha256(PROTOCOL_FILE),
                                                         git=H.git_state(), **out), indent=1) + "\n")
    return out


if __name__ == "__main__":
    if sys.argv[1:2] == ["fold"] and len(sys.argv) == 4:
        print(json.dumps(fold(int(sys.argv[2]), Path(sys.argv[3]))))
    elif sys.argv[1:] == ["report"]:
        report()
    else:
        raise SystemExit(__doc__)
