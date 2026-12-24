"""E32 (exploratory, protocol v22): PSANH beside comparators with the same inner choice, and its seasonal start.

The pooled LSTNet and the ridge choose epochs and penalty on an inner fold cut by the origin, as PSANH does (the refits
stored by `combined.py`). The seasonal start is ablated on PSANH itself: the same networks with levels started at zero.

Usage: python -m Unemployment_Forecast.matched zero YEAR | attribution YEAR | report
"""
from __future__ import annotations

import csv
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import adopted as M
from . import combined as B
from . import comparison as C
from . import deletion as X
from . import family_attribution as A
from . import heldout as H
from . import readings as R
from . import trajectory as T

PROTOCOL_FILE = M.PROTOCOL_FILE.with_name(M.PROTOCOL_FILE.name.replace("-v21", "-v22"))
OUT = H.RESULTS / "e32"
PSANH, HIGHWAY = "PSANH", "network with the highway"
REFITTED = {"LSTNet": T.SEEDS, "Ridge": (0,)}
LABEL = {"LSTNet": "Pooled LSTNet", "Ridge": "Ridge with country seasonal effects"}
DEVELOPMENT = (*range(2012, 2020), 2022)
FIVE = tuple(H.FIVE)
TOLERANCE = .001


def require_protocol() -> None:
    if not Path(PROTOCOL_FILE).exists():
        raise SystemExit(f"V22_GATE: {Path(PROTOCOL_FILE).name} does not exist; nothing of E32 runs before it")


def prepared(year: int) -> tuple:
    ns = H.pipeline(B.F.cutoff_of(year))
    ns.torch.set_num_threads(1)
    d = ns.sz.prepare()
    return ns, d, B.setup(ns, d, year)


# ---------------------------------------------------------------- fits

def zero(year: int) -> dict:
    """The networks of one fold with the seasonal levels started at zero: forecasts and levels by seed."""
    require_protocol()
    ns, d, s = prepared(year)
    ev, res = s["ev"], {}
    base = d["base"][ev][:, None]
    economies = {int(d["country"][i]): (d["keys"][i][0], int(d["group"][i])) for i in range(len(d["keys"]))}
    for seed in ns.m.SEEDS:
        net = B.fit_network(ns, d, s, B.NETWORK, seed, data_start=False)
        res[f"network|{seed}"] = net.forward_all(
            *ns.ph.tensors(d, ev, s["stats"], d["y"], d["x"], d["country"])[:7]).detach().numpy().astype(float) + base
        G, D = net.G.detach().numpy(), net.D.detach().numpy()
        res[f"levels|{seed}"] = np.array([G[g] + D[c] for c, (_, g) in sorted(economies.items(), key=lambda q: q[1][0])])
    (OUT / "zero").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "zero" / f"{year}.npz", country=np.array([d["keys"][k][0] for k in ev]),
                        origin=np.array([d["keys"][k][1] for k in ev]), y=d["y"][ev] + base, **res)
    return dict(year=year, origins=len(ev))


def attribution(year: int) -> dict:
    """Exact group Shapley values and deletion changes of the refitted LSTNet and ridge at the stored origins."""
    require_protocol()
    ns, d, s = prepared(year)
    ev, f = s["ev"], B.load(year)
    base, n_g = d["base"][ev][:, None], len(ns.ph.NAMES)
    full = tuple(range(n_g))
    data = {S: A.masked(ns, d, ev, set(S)) for r in range(n_g + 1) for S in itertools.combinations(full, r)}
    res, worst, residual = {}, 0., 0.
    for (name, seed), model in B.comparator_models(ns, d, s).items():
        v = {S: model(q) for S, q in data.items()}
        worst = max(worst, float(np.abs(v[full] + base - f["z"][f"{name}|{seed}"]).max()))
        phi = X.shapley_from_values(v, n_g)
        residual = max(residual, float(np.abs(phi.sum(0) - (v[full] - v[()])).max()))
        res[f"phi|{name}|{seed}"] = np.moveaxis(phi, 0, 1)
        for k in A.SIZES:
            t1, o1 = X.deletion({S: x[:, :1] for S, x in v.items()}, phi[:, :, :1], k)
            res[f"h1|{name}|{seed}|{k}"] = np.stack([t1[:, 0], o1[:, 0]], 1)
            res[f"path|{name}|{seed}|{k}"] = np.stack(A.path_deletion(v, phi, k), 1)
    (OUT / "attribution").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "attribution" / f"{year}.npz", deviation=worst, residual=residual, groups=np.array(ns.ph.NAMES), **res)
    return dict(year=year, deviation=worst, residual=residual)


# ---------------------------------------------------------------- R1: accuracy with one rule for every forecaster

def view_errors(folds: list) -> dict:
    """{view: {forecaster: {(country, origin): error}}}; the refits replace the stored LSTNet and ridge."""
    P, y = C.paths()
    out = dict(h1=C.one_quarter(), path={m: {k: T.path_mae(f, y[k]) for k, f in d.items()} for m, d in P.items()})
    fit = {PSANH: "combined", "LSTNet": "LSTNet", "Ridge": "Ridge"}
    new = {m: B.errors(folds, lambda f, n=n: f[n]) for m, n in fit.items()}
    names = [m for m in C.RANKED if m != C.PSANH]
    return {v: {PSANH: new[PSANH][v], **{m: new[m][v] if m in new else out[v][m] for m in names}} for v in out}


def by_step(folds: list, keys: set, get) -> list:
    e = [np.abs(get(f, i) - f["y"][i]) for f in folds for i, k in enumerate(f["keys"]) if k in keys]
    return np.nanmean(np.array(e, dtype=float), 0).tolist()


def accuracy(folds: list, err: dict) -> dict:
    P, _ = C.paths()
    boost = {}
    for year in H.FOLDS:
        for k, by in C.new_forecasts(year)[0]["Gradient boosting"].items():
            if T.fold_of(k[1]) == year:
                boost[k] = np.array([by.get(h, np.nan) for h in (1, 2, 3, 4)])
    for f in folds:
        f["Gradient boosting"] = np.array([boost.get(k, np.full(4, np.nan)) for k in f["keys"]])
    controls = {"network alone": B.errors(folds, lambda f: f["network"]), HIGHWAY: B.errors(folds, lambda f: f["PSANH"]),
                **{f"{m} and SARIMA": B.errors(folds, lambda f, m=m: B.with_sarima(f[m], f["sarima"])) for m in B.CONTROLS}}
    out = {}
    for v, d in err.items():
        tests = [dict(forecaster=m, **C.paired(d[PSANH], d[m])) for m in d if m != PSANH]
        C.holm(tests, "wilcoxon")
        eight = [dict(forecaster=t["forecaster"], wilcoxon=t["wilcoxon"]) for t in tests]
        eight.append(dict(forecaster=HIGHWAY, wilcoxon=C.paired(d[PSANH], controls[HIGHWAY][v])["wilcoxon"]))
        C.holm(eight, "wilcoxon")
        out[v] = dict(error=float(np.mean(list(d[PSANH].values()))), n=len(d[PSANH]), tests=tests, friedman=C.friedman(d),
                      controls={n: C.paired(d[PSANH], e[v]) for n, e in controls.items()},
                      with_highway_as_eighth={t["forecaster"]: t["wilcoxon_holm"] for t in eight})
    steps, keys = {}, set(err["path"][PSANH])
    stored = {"PSANH": "combined", "LSTNet": "LSTNet", "Ridge": "Ridge", "network alone": "network", HIGHWAY: "PSANH"}
    for m, n in stored.items():
        steps[m] = by_step(folds, keys, lambda f, i, n=n: f[n][i])
    for m in err["path"]:
        if m not in stored:
            steps[m] = by_step(folds, keys & set(P[m]), lambda f, i, m=m: P[m][f["keys"][i]])
    return dict(**out, steps=steps)


# ---------------------------------------------------------------- R2: the seasonal start

def starts(year: int) -> dict:
    """{version: {start: {(country, origin): (levels [4], outcomes [4])}}} of one fold."""
    z = np.load(OUT / "zero" / f"{year}.npz")
    keys = [(str(c), int(o)) for c, o in zip(z["country"], z["origin"])]
    network = np.mean([z[f"network|{s}"] for s in T.SEEDS], 0)
    if year in H.FOLDS:
        f = B.load(year)
        assert keys == f["keys"]
        data, sarima = f["network"], f["sarima"]
    else:
        acc = defaultdict(lambda: np.full((4, len(T.SEEDS)), np.nan))
        for r in csv.DictReader(open(M.PILOT / f"ridge-line-{year}.csv")):
            acc[r["country"], int(r["origin"])][int(r["h"]) - 1, T.SEEDS.index(int(r["seed"]))] = float(r["pred"])
        data = np.array([acc[k].mean(1) for k in keys])
        seasonal = defaultdict(lambda: np.full(4, np.nan))
        for r in csv.DictReader(open(M.PILOT / f"comparators-{year}.csv")):
            if r["model"] == "SARIMA" and r["pred"]:
                seasonal[r["country"], int(r["origin"])][int(r["h"]) - 1] = float(r["pred"])
        sarima = np.array([seasonal[k] for k in keys])
    mix = lambda level: np.where(np.isfinite(sarima), (level + sarima) / 2, level)
    pair = lambda level: {k: (level[i], z["y"][i]) for i, k in enumerate(keys)}
    return {PSANH: dict(data=pair(mix(data)), zero=pair(mix(network))), "network alone": dict(data=pair(data), zero=pair(network))}


def start_reading(years) -> dict:
    out = {}
    folds = [starts(y) for y in years]
    for version in (PSANH, "network alone"):
        both = {s: {k: v for f in folds for k, v in f[version][s].items()} for s in ("data", "zero")}
        out[version] = {}
        for v in ("h1", "path"):
            e = {s: {} for s in both}
            for s, d in both.items():
                for k, (f, y) in d.items():
                    miss = np.abs(f - y)[:1 if v == "h1" else 4]
                    if np.isfinite(miss).all() and (v == "h1" or T.in_window(k[1]) or k[1] < 4 * H.FOLDS[0] - 1):
                        e[s][k] = float(miss.mean())
            for name, inside in (("five", lambda c: c in FIVE), ("all", lambda c: True)):
                a, b = ({k: x for k, x in e[s].items() if inside(k[0])} for s in ("data", "zero"))
                assert set(a) == set(b)
                diff = {k: a[k] - b[k] for k in a}
                out[version][f"{v}, {name}"] = dict(
                    n=len(diff), data=float(np.mean(list(a.values()))), zero=float(np.mean(list(b.values()))), mean=float(np.mean(list(diff.values()))),
                    economy=C.cluster_interval(diff, 0), quarter=C.cluster_interval(diff, 1), better=int(sum(x < 0 for x in C.by_economy(diff).values())),
                    economies=len(C.by_economy(diff)))
    return out


def stability() -> dict:
    out = {}
    for y in H.FOLDS:
        z = np.load(OUT / "zero" / f"{y}.npz")
        out[y] = dict(zero=min(float(np.corrcoef(z[f"levels|{p}"].ravel(), z[f"levels|{q}"].ravel())[0, 1])
                               for p, q in itertools.combinations(T.SEEDS, 2)))
    data = json.loads((M.OUT / "summary.json").read_text())["season"]
    return {y: dict(v, data=data[str(y)]["lowest_correlation"]) for y, v in out.items()}


# ---------------------------------------------------------------- R3: attribution of the refits

def attribution_reading(folds: list) -> dict:
    zs = [np.load(OUT / "attribution" / f"{y}.npz") for y in H.FOLDS]
    out = dict(largest_deviation=max(float(z["deviation"]) for z in zs), residual=max(float(z["residual"]) for z in zs))
    if out["largest_deviation"] > TOLERANCE:
        return dict(out, admitted=False)
    names = [str(g) for g in zs[0]["groups"]]
    for v in ("h1", "path"):
        rows = [np.array([np.isfinite(f["y"][i, 0]) if v == "h1" else T.in_window(k[1]) and np.isfinite(f["y"][i]).all()
                          for i, k in enumerate(f["keys"])]) for f in folds]
        label = np.array([k[0] for f, r in zip(folds, rows) for k, on in zip(f["keys"], r) if on])
        pick = lambda key: np.concatenate([z[key][r] for z, r in zip(zs, rows)])
        out[v] = {}
        for m, seeds in REFITTED.items():
            phi = {s: pick(f"phi|{m}|{s}")[:, :, :1 if v == "h1" else 4] for s in seeds}
            size = np.mean([np.abs(p).mean(-1) for p in phi.values()], 0)
            rec = dict(cells=len(label), share=dict(zip(names, (100 * size.mean(0) / size.mean(0).sum()).tolist())), deletion={})
            for k in A.SIZES:
                t, o = np.mean([pick(f"{v}|{m}|{s}|{k}") for s in seeds], 0).T
                rec["deletion"][k] = dict(ratio=float(t.mean() / o.mean()), interval=np.quantile(C.ratio_draws(t, o, label), [.025, .975]).tolist())
            if len(seeds) > 1:
                flat = {s: p.reshape(len(label), -1) for s, p in phi.items()}
                rec["cosine_per_forecast"] = float(np.mean([((x * y).sum(1) / np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1)).mean()
                                                            for x, y in itertools.combinations(flat.values(), 2)]))
            out[v][m] = rec
    return dict(out, admitted=True)


# ---------------------------------------------------------------- R4: episodes, the Fund and 2026 with the refits

def refit_cells(model: str) -> dict:
    """{(country, origin, 1): absolute error} of a refit on folds 2008 to 2025."""
    level, y = defaultdict(list), {}
    for year in M.EARLY:
        z = np.load(M.OUT / "early" / f"{year}.npz")
        for i, k in enumerate(zip(z["country"], z["origin"])):
            for s in REFITTED[model]:
                level[str(k[0]), int(k[1])].append(z[f"{model}|{s}"][i, 0])
            y[str(k[0]), int(k[1])] = z["y"][i, 0]
    for f in sorted(M.PILOT.glob("lstnet-20*.csv" if model == "LSTNet" else "comparators-20*.csv")):
        for r in csv.DictReader(open(f)):
            if r["model"] == model and int(r["h"]) == 1 and r["pred"]:
                level[r["country"], int(r["origin"])].append(float(r["pred"]))
                y[r["country"], int(r["origin"])] = float(r["y"])
    for f in map(B.load, H.FOLDS):
        for i, k in enumerate(f["keys"]):
            level[k], y[k] = [f[model][i, 0]], f["y"][i, 0]
    return {(*k, 1): abs(float(np.mean(v)) - y[k]) for k, v in level.items() if np.isfinite(np.mean(v) - y[k])}


def episode_reading() -> dict:
    record = json.loads((R.out_dir("e19") / "control.json").read_text())
    every = {m: {k: abs(v[0] - v[1]) for k, v in c.items() if k[2] == 1} for m, c in R.episode_cells(record).items() if m != R.HYBRID}
    every |= {LABEL[m]: refit_cells(m) for m in REFITTED}
    ours = {}
    for y in M.EARLY:
        z = np.load(M.OUT / "early" / f"{y}.npz")
        f = np.mean([z[f"combined|{s}"] for s in T.SEEDS], 0)
        ours |= {(str(c), int(o), 1): abs(a - b) for c, o, a, b in zip(z["country"], z["origin"], f[:, 0], z["y"][:, 0]) if np.isfinite(a - b)}
    for k, (f, y) in {**M.pilot_paths(PSANH), **M.heldout_paths(PSANH)}.items():
        if np.isfinite(f[0] - y[0]):
            ours[k[0], k[1], 1] = abs(f[0] - y[0])
    every, out = {PSANH: ours, **{m: c for m, c in every.items() if c}}, {}
    for name, first, last in R.EPISODES:
        keys = sorted(k for k in set.intersection(*map(set, every.values())) if first <= (k[1] + 1) // 4 <= last)
        out[name] = dict(cells=len(keys), economies=len({k[0] for k in keys}), error={m: float(np.mean([c[k] for k in keys])) for m, c in every.items()},
                         difference={m: dict(mean=float(np.mean([ours[k] - c[k] for k in keys])),
                                             economy=C.cluster_interval({k[:2]: ours[k] - c[k] for k in keys}, 0)) for m, c in every.items() if m != PSANH})
    return out


def fund_reading(folds: list) -> dict:
    manifest = json.loads((R.out_dir("e20") / "raw-manifest.json").read_text())
    vintages = {f["vintage"]: R.parse_vintage(json.loads((R.out_dir("e20") / f["file"]).read_text())) for f in manifest["files"]}
    outcomes = R.annual_outcomes(R.read_csv(H.PIPELINE / "panel.csv"))
    stored = T.comparator_paths(T.records())
    paths = {m: stored[n] for m, n in R.MODELS.items() if n in stored}
    paths |= {LABEL[m]: {k: f[m][i] for f in folds for i, k in enumerate(f["keys"])} for m in REFITTED}
    changes = {PSANH: R.model_changes({k: f for k, (f, _) in M.heldout_paths(PSANH).items()}, outcomes),
               **{m: R.model_changes(p, outcomes) for m, p in paths.items()},
               **{m: {k: v for k, v in R.fund_changes(vintages, month).items() if k in outcomes} for m, month in R.FUND.items()}}
    err = R.annual_errors(outcomes, changes)
    return dict(n=len(err[PSANH]), economies=len({k[0] for k in err[PSANH]}), error={m: float(np.mean(list(e.values()))) for m, e in err.items()},
                difference={m: dict(mean=float(np.mean([err[PSANH][k] - e[k] for k in e])), economy=C.cluster_interval({k: err[PSANH][k] - e[k] for k in e}, 0))
                            for m, e in err.items() if m != PSANH})


def fresh_reading() -> dict:
    f, err = B.load(B.F.FRESH), {m: e for m, e in C.fresh_errors().items() if m in C.RANKED and m != C.PSANH}
    for m, n in ((PSANH, "combined"), ("LSTNet", "LSTNet"), ("Ridge", "Ridge")):
        e = np.abs(f[n] - f["y"])
        err[m] = {(*k, h): float(e[i, h - 1]) for i, k in enumerate(f["keys"]) for h in (1, 2, 3) if np.isfinite(e[i, h - 1])}
    out = {}
    for h in (1, 2, 3):
        keys = set.intersection(*[{k for k in e if k[2] == h} for e in err.values()])
        out[h] = dict(n=len(keys), error={m: float(np.mean([e[k] for k in keys])) for m, e in err.items()})
    return out


# ---------------------------------------------------------------- report

def report() -> dict:
    require_protocol()
    folds = [B.load(y) for y in H.FOLDS]
    err, group = view_errors(folds), dict(R.groups())
    by_horizon = M.interval_reading(PSANH, dict.fromkeys(group, "Panel"))["cells"]["All"]
    by_group = M.interval_reading(PSANH, group)["cells"]["All"]
    out = dict(protocol=PROTOCOL_FILE.name, protocol_sha256=H.sha256(PROTOCOL_FILE), git=H.git_state(), accuracy=accuracy(folds, err),
               start=dict(evaluation=start_reading(H.FOLDS), development=start_reading(DEVELOPMENT)), stability=stability(),
               attribution=attribution_reading(folds), economies=M.economy_reading(err), episodes=episode_reading(), fund=fund_reading(folds),
               fresh=fresh_reading(), group_condition={n: {k: c[k] for k in ("n", "coverage", "width", "score")}
                                                       for n, c in (("horizon and group", by_group), ("horizon alone", by_horizon))})
    (OUT / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    if sys.argv[1:2] in (["zero"], ["attribution"]) and len(sys.argv) == 3:
        print(json.dumps({"zero": zero, "attribution": attribution}[sys.argv[1]](int(sys.argv[2]))))
    elif sys.argv[1:] == ["report"]:
        report()
    else:
        raise SystemExit(__doc__)
