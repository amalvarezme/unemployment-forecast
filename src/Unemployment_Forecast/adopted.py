"""E31 (exploratory, protocol v21): the readings of the adopted PSANH, the combined version of `combined.py`.

Nothing here can change the model, its weight or its intervals. The errors that set an interval issued at origin o are
those of targets dated o or earlier, from fold 2012 on.

Usage: python -m Unemployment_Forecast.adopted early YEAR | levels YEAR | report | halves
"""
from __future__ import annotations

import csv
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.stats as st

from . import combined as B
from . import comparison as C
from . import heldout as H
from . import readings as R
from . import trajectory as T
from . import ulbiplot as U

PROTOCOL_FILE = B.PROTOCOL_FILE.with_name(B.PROTOCOL_FILE.name.replace("-v20", "-v21"))
PILOT = H.PIPELINE.parent / "path-pilot" / "runs"
ALPHA, FEWEST, EARLY, TOLERANCE = .1, 20, (2008, 2009, 2010, 2011), .001
PSANH, AR = "PSANH", "PSANH-AR"
OUT = H.RESULTS / "e31"


def require_protocol() -> None:
    if not Path(PROTOCOL_FILE).exists():
        raise SystemExit(f"V21_GATE: {Path(PROTOCOL_FILE).name} does not exist; no reading of the adopted PSANH before it")


# ---------------------------------------------------------------- forecasts of folds 2008 to 2025

def pilot_paths(version: str) -> dict:
    """{(country, origin): (seed-mean levels, outcomes)} of the development folds stored by the pilot; missing: NaN."""
    acc, y, sarima = defaultdict(list), {}, {}
    for f in sorted(PILOT.glob("psanh-20*.csv" if version == AR else "ridge-line-20*.csv")):
        for r in csv.DictReader(open(f)):
            k = r["country"], int(r["origin"]), int(r["h"])
            acc[k].append(float(r["pred"]))
            y[k] = float(r["y"])
    if version == PSANH:
        for f in sorted(PILOT.glob("comparators-20*.csv")):
            for r in csv.DictReader(open(f)):
                if r["model"] == "SARIMA" and np.isfinite(float(r["pred"] or "nan")):
                    sarima[r["country"], int(r["origin"]), int(r["h"])] = float(r["pred"])
    out = {}
    for k, v in acc.items():
        f, o = out.setdefault(k[:2], (np.full(4, np.nan), np.full(4, np.nan)))
        f[k[2] - 1] = (np.mean(v) + sarima[k]) / 2 if k in sarima else np.mean(v)
        o[k[2] - 1] = y[k]
    return out


def heldout_paths(version: str) -> dict:
    name = {PSANH: "combined", AR: "PSANH"}[version]
    return {k: (f[name][i], f["y"][i]) for f in map(B.load, H.FOLDS) for i, k in enumerate(f["keys"])}


# ---------------------------------------------------------------- R1 and R2: intervals and path band

def quantile(scores) -> float:
    """The ceil((n + 1)(1 - alpha))-th smallest score."""
    v = np.sort(np.asarray(scores, dtype=float))
    rank = int(np.ceil((len(v) + 1) * (1 - ALPHA) - 1e-9))
    return float(v[rank - 1]) if rank <= len(v) else float("inf")


def widths(paths: dict, origins, group: dict) -> tuple:
    """Half-widths of the separate intervals and of the path band, {(group, origin): [4]}, from resolved errors only."""
    rows = [(k[0], k[1], h, abs(f[h - 1] - y[h - 1])) for k, (f, y) in paths.items() for h in (1, 2, 3, 4)
            if np.isfinite(f[h - 1]) and np.isfinite(y[h - 1])]
    g, o, h, e = (np.array(x) for x in zip(*[(group[c], o, h, e) for c, o, h, e in rows]))
    whole = [(group[k[0]], k[1], np.abs(f - y)) for k, (f, y) in paths.items() if np.isfinite(f - y).all()]
    cell, band = {}, {}
    for at in sorted(set(origins)):
        past, scale = o + h <= at, {}
        for name in sorted(set(g)):
            half = []
            for k in (1, 2, 3, 4):
                own, pool = e[past & (h == k) & (g == name)], e[past & (h == k)]
                half.append(quantile(own if len(own) >= FEWEST else pool))
                scale[name, k] = (own if len(own) else pool).mean()
            cell[name, at] = np.array(half)
        size = {n: np.array([scale[n, k] for k in (1, 2, 3, 4)]) for n in sorted(set(g))}
        q = quantile([(a / size[n]).max() for n, start, a in whole if start + 4 <= at])
        for n in size:
            band[n, at] = q * size[n]
    return cell, band


def interval_reading(version: str, group: dict) -> dict:
    held = heldout_paths(version)
    cell, band = widths({**pilot_paths(version), **held}, [k[1] for k in held], group)
    rows, joint = [], []
    for (c, o), (f, y) in held.items():
        half, wide = cell[group[c], o], band[group[c], o]
        miss = np.abs(f - y)
        for h in range(4):
            if np.isfinite(miss[h]):
                rows.append((group[c], h + 1, miss[h] <= half[h], 2 * half[h], 2 * half[h] + 2 / ALPHA * max(miss[h] - half[h], 0)))
        if T.in_window(o) and np.isfinite(miss).all():
            joint.append((c, o, group[c], bool((miss <= wide).all()), 2 * wide.mean(), bool((miss <= half).all())))

    def cut(rs):
        return dict(n=len(rs), coverage=float(np.mean([r[2] for r in rs])), width=float(np.mean([r[3] for r in rs])),
                    score=float(np.mean([r[4] for r in rs])))
    names = sorted(set(group.values()))
    region = {"Latin America": [n for n in names if n in ("Pacific Alliance", "Other Latin America")],
              **{n: [n] for n in names if n not in ("Pacific Alliance", "Other Latin America")}, "All": names}
    return dict(cells={**{n: dict(cut([r for r in rows if r[0] == n]), by_h=[cut([r for r in rows if r[0] == n and r[1] == h])
                                                                             for h in (1, 2, 3, 4)]) for n in names},
                       "All": dict(cut(rows), by_h=[cut([r for r in rows if r[1] == h]) for h in (1, 2, 3, 4)])},
                paths={n: dict(n=len(js), band=float(np.mean([j[3] for j in js])), width=float(np.mean([j[4] for j in js])),
                               separate=float(np.mean([j[5] for j in js])))
                       for n, gs in region.items() for js in [[j for j in joint if j[2] in gs]]},
                inside={f"{j[0]}|{j[1]}": j[5] for j in joint},
                half={f"{n}|{o}": v.tolist() for (n, o), v in cell.items()}, band={f"{n}|{o}": v.tolist() for (n, o), v in band.items()})


# ---------------------------------------------------------------- R3 and R4: attribution and local biplot

def attributions() -> dict:
    """phi by seed on the origins of folds 2023 to 2025: {seed: [origins, groups, 4]}, with the origins."""
    folds = [B.load(y) for y in H.FOLDS]
    return dict(keys=[k for f in folds for k in f["keys"]], names=[str(g) for g in folds[0]["z"]["groups"]],
                y=np.concatenate([f["y"] for f in folds]),
                phi={s: np.concatenate([f["z"][f"phi|{s}"] for f in folds]) for s in T.SEEDS})


def attribution_reading(a: dict, group: dict) -> dict:
    label = np.array([group[k[0]] for k in a["keys"]])
    seen = np.isfinite(a["y"])
    size = np.mean([np.abs(p) for p in a["phi"].values()], 0)
    out = dict(names=a["names"], shares={})
    for g in ("all", *sorted(set(label))):
        m = seen & ((label == g) | (g == "all"))[:, None]
        total = np.array([[size[m[:, h], j, h].mean() for h in range(4)] for j in range(len(a["names"]))])
        out["shares"][g] = (100 * total / total.sum(0)).tolist()
    whole = np.array([T.in_window(k[1]) and bool(s.all()) for k, s in zip(a["keys"], seen)])
    for v, rows, hs in (("h1", seen[:, 0], 1), ("path", whole, 4)):
        cos, rho = [], []
        for p, q in itertools.combinations(T.SEEDS, 2):
            x, y = (a["phi"][s][rows][:, :, :hs].reshape(rows.sum(), -1) for s in (p, q))
            cos.append(((x * y).sum(1) / np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1)).mean())
            rho.append(st.spearmanr(*[np.abs(a["phi"][s][rows][:, :, :hs]).mean((0, 2)) for s in (p, q)]).statistic)
        out[v] = dict(origins=int(rows.sum()), cosine_per_forecast=float(np.mean(cos)), spearman_of_panel_shares=float(np.mean(rho)))
    return out


def biplot_reading(a: dict, inside: dict) -> dict:
    keep = [i for i, k in enumerate(a["keys"]) if f"{k[0]}|{k[1]}" in inside]
    keys = [a["keys"][i] for i in keep]
    mean = np.mean(list(a["phi"].values()), 0)[keep]
    labels = tuple(a["names"])
    X, features = U.features(mean.mean(-1), mean[:, :, 3] - mean[:, :, 0], labels)
    economies = sorted({c for c, _ in keys})
    regions = np.array([T.E16_GROUPS.index(T.group_of(c)) for c in economies])
    part = U.part_b(X, features, np.array([economies.index(c) for c, _ in keys]), regions)
    first, letters = part["seeds"][U.SEEDS[0]], "ABCDEF"
    own = [T.group_of(c) for c, _ in keys]
    clusters = {f"Cluster {letters[d]}": dict(n=b["n"], leading=list(b["leading"]), centre=np.asarray(b["centre"]).tolist(),
                                              arrows=np.asarray(b["arrows"]).tolist(),
                                              groups={g: int(sum(l == d and o == g for l, o in zip(first["labels"], own))) for g in T.E16_GROUPS})
                for d, b in part["biplots"].items()}
    status = ["not applicable" if g != "Europe" else "covered" if inside[f"{c}|{o}"] else "missed" for (c, o), g in zip(keys, own)]
    return dict(paths=len(keys), k=first["k"], verdict=part["verdict"], features=list(features), biplots=clusters,
                keys=[f"{c}|{o}" for c, o in keys], coords=np.asarray(first["coords"]).tolist(), group=own, tr3=status,
                clusters=[f"Cluster {letters[d]}" for d in first["labels"]],
                seeds={str(s): dict(k=r["k"], silhouette=float(r["silhouette"]), ami=float(r["ami"]), p=float(r["p_value"]), trust=float(r["trust"]))
                       for s, r in part["seeds"].items()})


# ---------------------------------------------------------------- R5: seasonal levels

def levels(year: int) -> dict:
    """Refits the three networks of a stored fold and keeps their seasonal levels if they reproduce its forecasts."""
    require_protocol()
    ns = H.pipeline(B.F.cutoff_of(year))
    ns.torch.set_num_threads(1)
    d = ns.sz.prepare()
    s = B.setup(ns, d, year)
    z, base = np.load(H.RESULTS / "e30" / "folds" / f"{year}.npz"), d["base"][s["ev"]][:, None]
    group = {int(d["country"][i]): int(d["group"][i]) for i in range(len(d["keys"]))}
    name = {int(d["country"][i]): d["keys"][i][0] for i in range(len(d["keys"]))}
    out, worst = {}, 0.
    for seed in ns.m.SEEDS:
        net = B.fit_network(ns, d, s, B.NETWORK, seed)
        f = net.forward_all(*ns.ph.tensors(d, s["ev"], s["stats"], d["y"], d["x"], d["country"])[:7]).detach().numpy().astype(float) + base
        worst = max(worst, float(np.abs(f - z[f"network|{seed}"]).max()))
        G, D = net.G.detach().numpy(), net.D.detach().numpy()
        out[str(seed)] = {name[c]: (G[group[c]] + D[c]).astype(float).tolist() for c in sorted(name)}
    rec = dict(year=year, largest_deviation=worst, admitted=worst <= TOLERANCE, levels=out)
    (OUT / "levels").mkdir(parents=True, exist_ok=True)
    (OUT / "levels" / f"{year}.json").write_text(json.dumps(rec, indent=1) + "\n")
    return dict(year=year, largest_deviation=worst)


def season_reading() -> dict:
    out = {}
    for y in H.FOLDS:
        r = json.loads((OUT / "levels" / f"{y}.json").read_text())
        if not r["admitted"]:
            out[y] = dict(admitted=False, largest_deviation=r["largest_deviation"])
            continue
        m = {s: np.array([v for _, v in sorted(l.items())]) for s, l in r["levels"].items()}
        out[y] = dict(admitted=True, largest_deviation=r["largest_deviation"], lowest_correlation=min(
            float(np.corrcoef(m[p].ravel(), m[q].ravel())[0, 1]) for p, q in itertools.combinations(sorted(m), 2)))
    return out


# ---------------------------------------------------------------- R6 to R9

def errors() -> dict:
    """{view: {forecaster: {(country, origin): error}}} on 2023 to 2025, as scored in E30."""
    P, y = C.paths()
    out = dict(h1={m: e for m, e in C.one_quarter().items()}, path={m: {k: T.path_mae(f, y[k]) for k, f in d.items()} for m, d in P.items()})
    ours = B.errors([B.load(f) for f in H.FOLDS], lambda f: f["combined"])
    for v in out:
        out[v] = {PSANH: ours[v], AR: out[v][C.PSANH], **{m: out[v][m] for m in C.RANKED if m != C.PSANH}}
    return out


def economy_reading(err: dict) -> dict:
    by = {v: {m: C.by_economy(e) for m, e in d.items()} for v, d in err.items()}
    lower = {}
    for v, d in err.items():
        lower[v] = {}
        for m in d:
            if m != PSANH:
                shared = sorted(set(d[PSANH]) & set(d[m]))
                x = C.by_economy({k: d[PSANH][k] - d[m][k] for k in shared})
                lower[v][m] = dict(lower=sum(q < 0 for q in x.values()), economies=len(x))
    return dict(by_economy=by, lower=lower)


def early(year: int) -> dict:
    require_protocol()
    return B.fold(year, OUT / "early" / f"{year}.npz", attribute=False)


def episode_reading() -> dict:
    record = json.loads((R.out_dir("e19") / "control.json").read_text())
    stored = {m: {k: abs(v[0] - v[1]) for k, v in c.items() if k[2] == 1} for m, c in R.episode_cells(record).items()}
    stored = {m: c for m, c in stored.items() if c}
    ours = {}
    for y in EARLY:
        z = np.load(OUT / "early" / f"{y}.npz")
        f = np.mean([z[f"combined|{s}"] for s in T.SEEDS], 0)
        ours |= {(str(c), int(o), 1): abs(a - b) for c, o, a, b in zip(z["country"], z["origin"], f[:, 0], z["y"][:, 0]) if np.isfinite(a - b)}
    for k, (f, y) in {**pilot_paths(PSANH), **heldout_paths(PSANH)}.items():
        if np.isfinite(f[0] - y[0]):
            ours[k[0], k[1], 1] = abs(f[0] - y[0])
    every, out = {PSANH: ours, AR: stored[R.HYBRID], **{m: c for m, c in stored.items() if m != R.HYBRID}}, {}
    for name, first, last in R.EPISODES:
        keys = sorted(k for k in set.intersection(*map(set, every.values())) if first <= (k[1] + 1) // 4 <= last)
        out[name] = dict(cells=len(keys), economies=len({k[0] for k in keys}), error={m: float(np.mean([c[k] for k in keys])) for m, c in every.items()},
                         difference={m: dict(mean=float(np.mean([ours[k] - c[k] for k in keys])),
                                             economy=C.cluster_interval({k[:2]: ours[k] - c[k] for k in keys}, 0)) for m, c in every.items() if m != PSANH})
    return out


def fund_reading() -> dict:
    manifest = json.loads((R.out_dir("e20") / "raw-manifest.json").read_text())
    vintages = {f["vintage"]: R.parse_vintage(json.loads((R.out_dir("e20") / f["file"]).read_text())) for f in manifest["files"]}
    outcomes = R.annual_outcomes(R.read_csv(H.PIPELINE / "panel.csv"))
    hybrid, _ = T.npz_trajectories(T.heldout_files())
    comparators = T.comparator_paths(T.records())
    changes = {PSANH: R.model_changes({k: f for k, (f, _) in heldout_paths(PSANH).items()}, outcomes), AR: R.model_changes(hybrid, outcomes)}
    changes |= {m: R.model_changes(comparators[n], outcomes) for m, n in R.MODELS.items() if n in comparators}
    changes |= {m: {k: v for k, v in R.fund_changes(vintages, month).items() if k in outcomes} for m, month in R.FUND.items()}
    err = R.annual_errors(outcomes, changes)
    return dict(n=len(err[PSANH]), economies=len({k[0] for k in err[PSANH]}), error={m: float(np.mean(list(e.values()))) for m, e in err.items()},
                difference={m: dict(mean=float(np.mean([err[PSANH][k] - e[k] for k in e])), economy=C.cluster_interval({k: err[PSANH][k] - e[k] for k in e}, 0))
                            for m, e in err.items() if m != PSANH})


def plane_reading(a: dict) -> dict:
    ours, at = heldout_paths(PSANH), {k: i for i, k in enumerate(a["keys"])}
    mean, own = np.mean(list(a["phi"].values()), 0), a["names"].index(B.OWN)
    base = {k: f[0] for k, f in T.comparator_paths(T.records())["persistence"].items()}
    keys = sorted(k for k, (f, y) in ours.items() if T.in_window(k[1]) and np.isfinite(f - y).all() and k in base)
    tests = []
    for name, q in C.planes(keys, OUT / "planes.json").items():
        if name.startswith("Informality"):
            continue
        ks = [(c, o) for c, o, _ in q["implied"]]
        cycle, label = np.array([v for _, _, v in q["implied"]]), np.array([c for c, _ in ks])
        for target, x in {"own-history attribution, four quarters": [mean[at[k]][own, 3] for k in ks],
                          "forecast change, four quarters": [ours[k][0][3] - base[k] for k in ks],
                          "observed change, four quarters": [ours[k][1][3] - base[k] for k in ks]}.items():
            tests.append(dict(plane=name, target=target, **C.rank_correlation(cycle, np.array(x), label)))
    for t, p in zip(tests, C.E.benjamini_hochberg([t["p"] for t in tests])):
        t["p_bh"] = float(p)
    return dict(tests=tests, established=sum(t["p_bh"] < .05 for t in tests))


def example_reading(intervals: dict, group: dict) -> dict:
    """The four economies and the origin of E10's examples, with the forecasts scored in E30."""
    old, f = json.loads((H.RESULTS / "illustrative" / "e10-examples.json").read_text()), B.load(H.FOLDS[0])
    out = {}
    for c, e in old.items():
        i = f["keys"].index((c, e["origin"]))
        key = f"{group[c]}|{e['origin']}"
        out[c] = {k: e[k] for k in ("group", "origin", "t_input", "y_input", "t_output", "target")} | dict(
            predictions={PSANH: f["combined"][i].tolist(), "SARIMA": f["sarima"][i].tolist(), "Pooled LSTNet": e["predictions"]["Pooled LSTNet"]},
            interval=intervals["half"][key], band=intervals["band"][key])
    return out


# ---------------------------------------------------------------- after the report: what each half attributes

def halves() -> dict:
    """Not declared in v21; added after the report. Splits the attribution of the average into its two halves. The
    seasonal model answers only to the unemployment history and to participation with employment, whose contributions
    offset each other, so the shares are also read with those two groups taken together."""
    require_protocol()
    group, a = dict(R.groups()), attributions()
    names, label = a["names"], np.array([group[k[0]] for k in a["keys"]])
    own, work = names.index(B.OWN), names.index(B.WORK)
    ns = H.pipeline(B.F.cutoff_of(H.FOLDS[-1]))
    panel = ns.m.load()
    sar = np.zeros((len(a["keys"]), len(names), 4))
    for i, k in enumerate(a["keys"]):
        v = B.sarima_values(B.F.country_series(panel, *k), k[1])
        if v is not None:
            sar[i, own] = ((v[True, False] - v[False, False]) + (v[True, True] - v[False, True])) / 4
            sar[i, work] = ((v[False, True] - v[False, False]) + (v[True, True] - v[True, False])) / 4
    has = np.abs(sar).sum((1, 2)) > 0
    phi, net = a["phi"], {s: p - sar for s, p in a["phi"].items()}
    seen, rest = np.isfinite(a["y"]), [j for j in range(len(names)) if j not in (own, work)]

    def shares(size, m):
        t = np.array([[size[m[:, h], j, h].mean() for h in range(4)] for j in range(size.shape[1])])
        return (100 * t / t.sum(0)).tolist()

    size = lambda p: np.mean([np.abs(x) for x in p.values()], 0)
    joined = {s: np.concatenate([p[:, rest], p[:, [own, work]].sum(1, keepdims=True)], 1) for s, p in phi.items()}
    mean = np.mean(list(phi.values()), 0)
    out = dict(origins=len(has), with_seasonal_model=int(has.sum()), names=names, joined_names=[names[j] for j in rest] + ["the two rate groups together"],
               network_shares={}, joined_shares={}, size_pp={})
    for g in ("all", *sorted(set(label))):
        r = (label == g) | (g == "all")
        out["network_shares"][g], out["joined_shares"][g] = shares(size(net), seen & r[:, None]), shares(size(joined), seen & r[:, None])
        q = r & has & seen[:, 0]
        out["size_pp"][g] = dict(own=float(np.abs(mean[q, own, 0]).mean()), work=float(np.abs(mean[q, work, 0]).mean()),
                                 together=float(np.abs(mean[q, own, 0] + mean[q, work, 0]).mean()),
                                 opposite_sign=float((np.sign(mean[q, own, 0]) != np.sign(mean[q, work, 0])).mean()))
    for v, hs in (("h1", 1), ("path", 4)):
        rows = seen[:, :hs].all(1)
        out[f"network_seed_cosine_{v}"] = float(np.mean([
            ((x * y).sum(1) / np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1)).mean()
            for x, y in (tuple(net[s][rows][:, :, :hs].reshape(rows.sum(), -1) for s in pair) for pair in itertools.combinations(T.SEEDS, 2))]))
    size_net = size(net)
    inside = json.loads((OUT / "summary.json").read_text())["intervals"][PSANH]["inside"]
    out["network_biplot"] = biplot_reading(dict(a, phi=net), inside)
    out["economies"] = {c: names[int(np.argmax(np.mean([size_net[i, :, h] for i, k in enumerate(a["keys"]) for h in range(4)
                                                          if k[0] == c and seen[i, h]], 0) * (np.arange(len(names)) != names.index("country identity"))))]
                        for c in sorted(group)}
    out["economies_joined"] = {c: float(np.mean([np.abs(mean[i, own] + mean[i, work]).mean() for i, k in enumerate(a["keys"]) if k[0] == c])) for c in sorted(group)}
    (OUT / "halves.json").write_text(json.dumps(dict(declared=False, note=" ".join(halves.__doc__.split()), git=H.git_state(), **out), indent=1) + "\n")
    return out


def report() -> dict:
    require_protocol()
    group, a = dict(R.groups()), attributions()
    iv = {v: interval_reading(v, group) for v in (PSANH, AR)}
    out = dict(intervals=iv, attribution=attribution_reading(a, group), biplot=biplot_reading(a, iv[PSANH]["inside"]), season=season_reading(),
               economies=economy_reading(errors()), episodes=episode_reading(), fund=fund_reading(), planes=plane_reading(a),
               examples=example_reading(iv[PSANH], group))
    (OUT / "summary.json").write_text(json.dumps(dict(protocol=PROTOCOL_FILE.name, protocol_sha256=H.sha256(PROTOCOL_FILE), git=H.git_state(), **out),
                                                 indent=1) + "\n")
    return out


if __name__ == "__main__":
    if sys.argv[1:] in (["report"], ["halves"]):
        dict(report=report, halves=halves)[sys.argv[1]]()
    elif sys.argv[1:2] in (["early"], ["levels"]) and len(sys.argv) == 3:
        print(json.dumps(dict(early=early, levels=levels)[sys.argv[1]](int(sys.argv[2]))))
    else:
        raise SystemExit(__doc__)
