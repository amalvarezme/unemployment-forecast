"""E26 to E28 (exploratory, protocol v18): forecaster families at one quarter and over the whole path, the attributions
of the pooled forecasters, and the bridge between the phase planes, the attributions and the forecasts.

Usage: python -m Unemployment_Forecast.comparison e26|e27|e28
"""
from __future__ import annotations

import csv
import itertools
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy import stats as st

from . import evaluation as E
from . import families as F
from . import heldout as H
from . import trajectory as T

DRAWS = 2000
PSANH = "PSANH"
STORED = {"persistence": "Persistence", "seasonal naive": "Seasonal naive", "local linear, per country": "Local linear",
          "pooled ridge + country seasonal effects": "Ridge", "LSTNet (pooled)": "LSTNet"}
SARIMA_H1 = "SARIMA regression, per country (h=1)"
NEW = {F.SARIMA: "SARIMA", F.BOOSTING: "Gradient boosting", F.COUNTRY_LSTNET: "LSTNet with country"}
ORDER = ("Persistence", "Seasonal naive", "SARIMA", "Local linear", "Ridge", "Gradient boosting", "LSTNet",
         "LSTNet with country", PSANH)
RANKED = tuple(m for m in ORDER if m != "LSTNet with country")          # the eight; the ninth reads the seasonal term


# ---------------------------------------------------------------- statistics

def by_economy(errors: dict) -> dict:
    """{(country, origin): error} -> {country: mean error}."""
    acc = defaultdict(list)
    for (c, _), e in errors.items():
        acc[c].append(e)
    return {c: float(np.mean(v)) for c, v in acc.items()}


def cluster_interval(diff: dict, unit: int) -> list:
    """95% interval of the mean difference, resampling economies (unit 0) or quarters (unit 1) whole."""
    acc = defaultdict(list)
    for k, x in diff.items():
        acc[k[unit]].append(x)
    s, n = np.array([[sum(v), len(v)] for _, v in sorted(acc.items())]).T
    draw = np.random.default_rng(0).integers(0, len(s), (DRAWS, len(s)))
    return np.quantile(s[draw].sum(1) / n[draw].sum(1), [.025, .975]).tolist()


def paired(a: dict, b: dict) -> dict:
    """Forecaster a against b on the origins both forecast; the test unit is the economy's mean difference."""
    keys = sorted(set(a) & set(b))
    diff = {k: a[k] - b[k] for k in keys}
    x = np.array(list(by_economy(diff).values()))
    rank = st.rankdata(np.abs(x))
    return dict(n=len(keys), economies=len(x), mean=float(np.mean(list(diff.values()))), economy=cluster_interval(diff, 0),
                quarter=cluster_interval(diff, 1), wilcoxon=float(st.wilcoxon(x).pvalue), t=float(st.ttest_1samp(x, 0).pvalue),
                shapiro=float(st.shapiro(x).pvalue), rank_biserial=float((rank[x > 0].sum() - rank[x < 0].sum()) / rank.sum()),
                better=int((x < 0).sum()), error_a=float(np.mean([a[k] for k in keys])), error_b=float(np.mean([b[k] for k in keys])))


def friedman(errors: dict) -> dict:
    """Mean ranks over the economies every forecaster covers, on the origins they all forecast."""
    names = list(errors)
    keys = set.intersection(*[set(errors[m]) for m in names])
    means = {m: by_economy({k: errors[m][k] for k in keys}) for m in names}
    X = np.array([[means[m][c] for m in names] for c in sorted(means[names[0]])])
    ranks = np.apply_along_axis(st.rankdata, 1, X)
    n, k = X.shape
    return dict(economies=n, origins=len(keys), p=float(st.friedmanchisquare(*X.T).pvalue),
                critical_difference=float(st.studentized_range.ppf(.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * n))),
                ranks={m: float(r) for m, r in zip(names, ranks.mean(0))},
                first={m: int((ranks[:, i] == 1).sum()) for i, m in enumerate(names)},
                error={m: float(np.mean([errors[m][q] for q in keys])) for m in names})


def holm(tests: list, key: str) -> None:
    for t, p in zip(tests, E.holm([t[key] for t in tests])[0]):
        t[key + "_holm"] = float(p)


# ---------------------------------------------------------------- E26

def new_forecasts(year: int) -> dict:
    """{model: {(country, origin): {h: seed-mean level}}}, and the outcomes the fold scores."""
    acc, y = defaultdict(lambda: defaultdict(lambda: defaultdict(list))), {}
    for r in csv.DictReader(open(H.RESULTS / "e26" / "runs" / str(year) / "predictions.csv")):
        acc[NEW[r["model"]]][r["country"], int(r["origin"])][int(r["h"])].append(float(r["pred"]))
        if r["scored"] == "1":
            y[r["country"], int(r["origin"]), int(r["h"])] = float(r["y"])
    return {m: {k: {h: float(np.mean(v)) for h, v in by.items()} for k, by in d.items()} for m, d in acc.items()}, y


def one_quarter() -> dict:
    out = defaultdict(dict)
    for (c, o, h), (f, y) in H.forecasts("predictions.csv", "final").items():
        if h == 1:
            out[PSANH][c, o] = abs(f - y)
    for model, name in STORED.items():
        for (c, o, h), (f, y) in H.forecasts("comparators.csv", model).items():
            if h == 1:
                out[name][c, o] = abs(f - y)
    for year in H.FOLDS:
        pred, y = new_forecasts(year)
        for m, d in pred.items():
            for (c, o), by in d.items():
                if 1 in by and (c, o, 1) in y:
                    out[m][c, o] = abs(by[1] - y[c, o, 1])
    return {m: out[m] for m in ORDER}


def sarima_deviation() -> tuple:
    """The new SARIMA's first step against the stored one-quarter regression."""
    old = H.forecasts("comparators.csv", SARIMA_H1)
    new = {(c, o): by[1] for y in H.FOLDS for (c, o), by in new_forecasts(y)[0]["SARIMA"].items() if 1 in by}
    dev = [abs(new[c, o] - f) for (c, o, h), (f, _) in old.items()]
    return len(dev), max(dev)


def paths() -> tuple:
    """Whole-path forecasts of every forecaster at the origins E16 scores, and their outcomes."""
    hybrid, outcomes = T.npz_trajectories(T.heldout_files())
    scored = {(t["country"], t["origin"]): t["y"] for t in T.scored(T.trajectories(hybrid, outcomes))}
    out = {PSANH: hybrid}
    for model, d in T.comparator_paths(T.records()).items():
        if model in STORED:
            out[STORED[model]] = d
    for year in H.FOLDS:
        for m, d in new_forecasts(year)[0].items():
            for (c, o), by in d.items():
                if T.fold_of(o) == year and len(by) == 4:
                    out.setdefault(m, {})[c, o] = np.array([by[h] for h in (1, 2, 3, 4)])
    return {m: {k: out[m][k] for k in scored if k in out[m] and np.isfinite(out[m][k]).all()} for m in ORDER}, scored


def view(errors: dict) -> dict:
    tests = [dict(forecaster=m, **paired(errors[PSANH], errors[m])) for m in ORDER if m != PSANH]
    holm(tests, "wilcoxon")
    holm(tests, "t")
    return dict(error={m: dict(mean=float(np.mean(list(errors[m].values()))), n=len(errors[m]),
                               economies=len({c for c, _ in errors[m]})) for m in ORDER},
                friedman=friedman({m: errors[m] for m in RANKED}), tests=tests)


def fresh_errors() -> dict:
    """{forecaster: {(country, origin, h): absolute error}} on the targets of 2026 Q1 to Q3."""
    labels = {"Hybrid without GDP": PSANH, "Pooled LSTNet without GDP": "LSTNet", "Local linear": "Local linear",
              "Ridge with country seasonal effects without GDP": "Ridge", "Seasonal naive": "Seasonal naive", "Persistence": "Persistence"}
    err = defaultdict(dict)
    for r in csv.DictReader(open(H.RESULTS / "e22" / "errors.csv")):
        if r["forecaster"] in labels and r["absolute_error"] not in ("", "nan"):
            err[labels[r["forecaster"]]][r["country"], int(r["origin"]), int(r["h"])] = float(r["absolute_error"])
    pred, y = new_forecasts(F.FRESH)
    for m, d in pred.items():
        for (c, o), by in d.items():
            for h, f in by.items():
                if (c, o, h) in y:
                    err[m][c, o, h] = abs(f - y[c, o, h])
    return err


def fresh() -> dict:
    """Errors on 2026 Q1 to Q3 by horizon, without a test, on the cells every forecaster covers."""
    err, out = fresh_errors(), {}
    for h in (1, 2, 3):
        keys = set.intersection(*[{k for k in err[m] if k[2] == h} for m in ORDER])
        out[h] = dict(n=len(keys), error={m: float(np.mean([err[m][k] for k in keys])) for m in ORDER})
    return out


def e26() -> dict:
    F.require_protocol(H.FOLDS[0])
    P, y = paths()
    n, dev = sarima_deviation()
    out = dict(sarima_check=dict(cells=n, largest_deviation=dev), one_quarter=view(one_quarter()),
               path=view({m: {k: T.path_mae(f, y[k]) for k, f in d.items()} for m, d in P.items()}), fresh=fresh())
    return save("e26", out)


# ---------------------------------------------------------------- E27

SEEDS = {PSANH: T.SEEDS, "LSTNet": T.SEEDS, "Ridge": (0,), "Gradient boosting": (0,)}


def attributions() -> dict:
    zs = [np.load(H.RESULTS / "e27" / "folds" / f"{y}.npz") for y in H.FOLDS]
    return dict(zs=zs, groups=[str(g) for g in zs[0]["groups"]])


def of_view(zs, v: str, key: str):
    """One stored array over the folds, restricted to the cells of a view."""
    return np.concatenate([z[key][z["h1" if v == "h1" else "path"]] for z in zs])


def ratio_draws(top, other, label):
    names = sorted(set(label))
    T_, O_ = (np.array([x[label == c].sum() for c in names]) for x in (top, other))
    draw = np.random.default_rng(0).integers(0, len(names), (DRAWS, len(names)))
    return T_[draw].sum(1) / O_[draw].sum(1)


def e27() -> dict:
    a = attributions()
    zs, out = a["zs"], dict(groups=a["groups"], checks=[c for z in a["zs"] for c in z["checks"].tolist()])
    for v in ("h1", "path"):
        label = of_view(zs, v, "country")
        names, logs, res, tests = sorted(set(label)), {}, {}, []
        for m, seeds in SEEDS.items():
            res[m] = dict(cells=len(label), deletion={}, share={})
            phi = {s: of_view(zs, v, f"{m}|{s}|phi")[:, :, :1 if v == "h1" else 4] for s in seeds}
            size = np.mean([np.abs(p).mean(-1) for p in phi.values()], 0)
            res[m]["share"] = dict(zip(a["groups"], (100 * size.mean(0) / size.mean(0).sum()).round(2).tolist()))
            for k in (1, 2, 3):
                t, o = np.mean([of_view(zs, v, f"{m}|{s}|{v}|{k}") for s in seeds], 0).T
                res[m]["deletion"][k] = dict(top=float(t.mean()), other=float(o.mean()), ratio=float(t.mean() / o.mean()),
                                             interval=np.quantile(ratio_draws(t, o, label), [.025, .975]).tolist())
                logs[m, k] = np.array([np.log(t[label == c].mean() / o[label == c].mean()) for c in names])
            if len(seeds) > 1:
                cos, rho = [], []
                for p, q in itertools.combinations(seeds, 2):
                    x, y = phi[p].reshape(len(label), -1), phi[q].reshape(len(label), -1)
                    cos.append(((x * y).sum(1) / np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1)).mean())
                    rho.append(st.spearmanr(*[np.abs(phi[s]).mean((0, 2)) for s in (p, q)]).statistic)
                res[m]["seeds"] = dict(cosine_per_forecast=float(np.mean(cos)), spearman_of_panel_shares=float(np.mean(rho)))
        for m, k in itertools.product([x for x in SEEDS if x != PSANH], (1, 2, 3)):
            x = logs[PSANH, k] - logs[m, k]
            tests.append(dict(forecaster=m, k=k, median_ratio=float(np.exp(np.median(x))), higher=int((x > 0).sum()),
                              economies=len(x), wilcoxon=float(st.wilcoxon(x).pvalue)))
        holm(tests, "wilcoxon")
        out[v] = dict(forecasters=res, tests=tests)
    return save("e27", out)


# ---------------------------------------------------------------- E28

PLANE_JOB = r'''
import json, os, sys, io, contextlib
sys.path.insert(0, os.getcwd())
import numpy as np, mixed as m
m.CUTOFF = int(sys.argv[2])
import explain3 as e3
keys = [tuple(k) for k in json.loads(sys.stdin.read())]
out = {}
for name, pair in e3.PLANES.items():
    Z, DZ, own, std = e3.plane(pair, until=2023 * 4)
    A, w, damping = e3.fit(Z, DZ)
    jump = np.linalg.matrix_power(np.eye(2) + A, 4) - np.eye(2)
    turn = {c: float(e3.fit(Z[own == c], DZ[own == c])[1]) for c in sorted(set(own))}
    implied = []
    for c, o in keys:
        ma = e3.averages(c, pair, o + 1).get(o) if c in std else None
        if ma is not None:
            mu, sd = std[c]
            implied.append([c, o, float((jump @ ((ma - mu) / sd))[0] * sd[0] * (-1 if pair[0] == "e" else 1))])
    out[name] = dict(w=float(w), turn=turn, implied=implied)
json.dump(out, open(sys.argv[1], "w"))
'''


def planes(keys, out=None) -> dict:
    out = out or H.RESULTS / "e28" / "planes.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, MIXED_PANEL_EUROSTAT_RAW=str(H.RAW / "eurostat"), PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, "-c", PLANE_JOB, str(out), str(H.WINDOW[1])], input=json.dumps(keys), text=True,
                   cwd=H.PIPELINE, env=env, check=True)
    return json.loads(out.read_text())


def rank_correlation(x, y, label) -> dict:
    """Spearman correlation with a 95% interval and a two-sided p-value from resampled economies."""
    names = sorted(set(label))
    at = {c: np.where(label == c)[0] for c in names}
    rng = np.random.default_rng(0)
    draws = np.array([st.spearmanr(x[i], y[i]).statistic for i in
                      (np.concatenate([at[names[j]] for j in rng.integers(0, len(names), len(names))]) for _ in range(DRAWS))])
    p = min(1., 2 * (min((draws <= 0).sum(), (draws >= 0).sum()) + 1) / (DRAWS + 1))
    return dict(rho=float(st.spearmanr(x, y).statistic), interval=np.quantile(draws, [.025, .975]).tolist(), p=float(p),
                n=len(x), economies=len(names))


def e28() -> dict:
    F.require_protocol(H.FOLDS[0])
    P, y = paths()
    zs = attributions()["zs"]
    groups = attributions()["groups"]
    phi, base = {}, {}
    for z in zs:
        mean = np.mean([z[f"{PSANH}|{s}|phi"] for s in T.SEEDS], 0)
        size = np.mean([np.abs(z[f"{PSANH}|{s}|phi"]) for s in T.SEEDS], 0)
        for i, (c, o) in enumerate(zip(z["country"], z["origin"])):
            if z["path"][i]:
                phi[str(c), int(o)] = mean[i], size[i]
    for k, f in T.comparator_paths(T.records())["persistence"].items():         # the last observed rate
        base[k] = f[0]
    keys = sorted(y)
    pl = planes(keys)
    own, corr, tests = groups.index("own unemployment history"), {}, []
    for name, q in pl.items():
        if name.startswith("Informality"):
            continue
        label = np.array([c for c, _, _ in q["implied"]])
        ks = [(c, o) for c, o, _ in q["implied"]]
        cyc = np.array([v for _, _, v in q["implied"]])
        targets = {"own-history attribution, four quarters": np.array([phi[k][0][own, 3] for k in ks]),
                   "forecast change, four quarters": np.array([P[PSANH][k][3] - base[k] for k in ks]),
                   "observed change, four quarters": np.array([y[k][3] - base[k] for k in ks])}
        for t, x in targets.items():
            tests.append(dict(plane=name, target=t, **rank_correlation(cyc, x, label)))
        region = np.array([T.group_of(c) for c in label])
        corr[name] = {g: rank_correlation(cyc[region == g], targets["forecast change, four quarters"][region == g], label[region == g])
                      for g in sorted(set(region)) if len(set(label[region == g])) >= 5}
    for t, p in zip(tests, E.benjamini_hochberg([t["p"] for t in tests])):
        t["p_bh"] = float(p)
    emb = json.loads((H.RESULTS / "illustrative" / "e17-embedding.json").read_text())
    cluster = defaultdict(Counter)
    for k, c in zip(emb["keys"], emb["clusters"]):
        cluster[k.split("|")[0]][c.replace("Cluster ", "")] += 1
    h1 = {m: by_economy(e) for m, e in one_quarter().items()}
    whole = {m: by_economy({k: T.path_mae(f, y[k]) for k, f in d.items()}) for m, d in P.items()}
    season = groups.index("country identity")
    rows = []
    for c in sorted({c for c, _ in keys}):
        size = np.mean([phi[k][1] for k in keys if k[0] == c], 0)
        others = [i for i in range(len(groups)) if i != season]
        share = 100 * size / size.sum(0)
        top, n = cluster[c].most_common(1)[0]
        rows.append(dict(country=c, group=T.group_of(c), h1=h1[PSANH][c], h1_lstnet=h1["LSTNet"][c], path=whole[PSANH][c],
                         path_lstnet=whole["LSTNet"][c], season_share_h1=float(share[season, 0]),
                         leading_h1=groups[int(size[:, 0].argmax())], leading_path=groups[int(size.mean(1).argmax())],
                         leading_after_season_h1=groups[max(others, key=lambda i: size[i, 0])],
                         leading_after_season_path=groups[max(others, key=lambda i: size[i].mean())],
                         cluster=top if n > sum(cluster[c].values()) / 2 else "mixed",
                         **{name.split(" (")[0]: "with the panel" if np.sign(q["turn"][c]) == np.sign(q["w"]) else "against"
                            for name, q in pl.items() if c in q["turn"]}))
    H.write_csv(H.RESULTS / "e28" / "economies.csv", rows)
    return save("e28", dict(tests=tests, by_group=corr, economies=rows))


def save(name: str, out: dict) -> dict:
    folder = H.RESULTS / name
    folder.mkdir(parents=True, exist_ok=True)
    path = F.PROTOCOL_FILE
    (folder / "summary.json").write_text(json.dumps(dict(protocol=path.name, protocol_sha256=H.sha256(path), git=H.git_state(), **out),
                                                    indent=1) + "\n")
    return out


if __name__ == "__main__":
    print(json.dumps(dict(e26=e26, e27=e27, e28=e28)[sys.argv[1]](), indent=1)[:200])
