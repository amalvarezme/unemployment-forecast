"""Attribution and deletion of the pooled forecasters by economy, read from the stored folds; nothing is fitted.

Not declared in v22; added after the results were known, at the request of the final judge and of the operator.
Three readings on the held-out folds, seeds averaged as in E31 and E32:
  shares    share of the absolute group attribution of PSANH in each economy (the two rate groups joined and apart);
  ratios    first-group deletion ratio of each pooled forecaster in each economy, with Wilcoxon tests over economies;
  offset    the deletion ratios of the panel with and without the economy where the two rate groups offset most.

Usage: python -m Unemployment_Forecast.by_economy
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy import stats

from . import combined as B
from . import comparison as C
from . import family_attribution as A
from . import heldout as H
from . import readings as R
from . import trajectory as T

OUT = H.RESULTS / "e32"
PSANH, BOOSTING = "PSANH", "Gradient boosting"
SEEDS = {PSANH: T.SEEDS, "LSTNet": T.SEEDS, "Ridge": (0,), BOOSTING: (0,)}
VIEWS = {"h1": 1, "path": 4}


def aligned(z, keys: list) -> np.ndarray:
    """Rows of `z` in the order of `keys`; a key it does not hold is an error."""
    at = {(str(c), int(o)): i for i, (c, o) in enumerate(zip(z["country"], z["origin"]))}
    return np.array([at[k] for k in keys])


def deletion(model: str, view: str, k: int, folds: list) -> np.ndarray:
    """[n, 2] change when the k groups ranked first are masked, and its mean over the other choices of k groups."""
    rows = []
    for year, f in zip(H.FOLDS, folds):
        if model == PSANH:
            rows.append(np.mean([f["z"][f"{view}|{s}|{k}"] for s in SEEDS[model]], 0))
        elif model == BOOSTING:
            z = np.load(H.RESULTS / "e27" / "folds" / f"{year}.npz")
            rows.append(z[f"{model}|0|{view}|{k}"][aligned(z, f["keys"])])
        else:
            z = np.load(OUT / "attribution" / f"{year}.npz")
            rows.append(np.mean([z[f"{view}|{model}|{s}|{k}"] for s in SEEDS[model]], 0))
    return np.concatenate(rows)


def scored(view: str, folds: list) -> np.ndarray:
    return np.array([np.isfinite(y[0]) if view == "h1" else T.in_window(k[1]) and np.isfinite(y).all()
                     for f in folds for k, y in zip(f["keys"], f["y"])])


def ratio(pair: np.ndarray, label: np.ndarray) -> dict:
    top, other = pair.T
    return dict(ratio=float(top.mean() / other.mean()), interval=np.quantile(C.ratio_draws(top, other, label), [.025, .975]).tolist())


def report() -> dict:
    folds, group = [B.load(y) for y in H.FOLDS], dict(R.groups())
    label = np.array([k[0] for f in folds for k in f["keys"]])
    names = [str(g) for g in folds[0]["z"]["groups"]]
    own, work = names.index(B.OWN), names.index(B.WORK)
    rest = [j for j in range(len(names)) if j not in (own, work)]
    phi = {s: np.concatenate([f["z"][f"phi|{s}"] for f in folds]) for s in T.SEEDS}
    joined = {s: np.concatenate([p[:, [own, work]].sum(1, keepdims=True), p[:, rest]], 1) for s, p in phi.items()}
    out = dict(declared=False, note=" ".join(__doc__.split("\n\n")[1].split()), git=H.git_state(), group=group,
               names=["the two rate groups together"] + [names[j] for j in rest], cells={}, shares={}, rate_groups={}, ratios={}, tests={}, offset={})
    for v, hs in VIEWS.items():
        on = scored(v, folds)
        size = np.mean([np.abs(p[:, :, :hs]).mean(-1) for p in joined.values()], 0)
        apart = {j: np.mean([np.abs(p[:, j, :hs]).mean(-1) for p in phi.values()], 0) for j in (own, work)}
        out["cells"][v] = {c: int((on & (label == c)).sum()) for c in sorted(group)}
        out["shares"][v], out["rate_groups"][v] = {}, {}
        for c in sorted(group):
            r = on & (label == c)
            t = size[r].mean(0)
            out["shares"][v][c] = (100 * t / t.sum()).tolist()
            out["rate_groups"][v][c] = dict(history=float(apart[own][r].mean()), work=float(apart[work][r].mean()), together=float(t[0]))
        first = {m: deletion(m, v, 1, folds) for m in SEEDS}
        by = {m: {c: float(np.divide(*d[on & (label == c)].mean(0))) for c in sorted(group)} for m, d in first.items()}
        out["ratios"][v] = by
        tests = []
        for m in SEEDS:
            if m != PSANH:
                x = np.array([np.log(by[PSANH][c] / by[m][c]) for c in sorted(group)])
                tests.append(dict(against=m, higher=int((x > 0).sum()), wilcoxon=float(stats.wilcoxon(x).pvalue)))
        C.holm(tests, "wilcoxon")
        out["tests"][v] = dict(pairs=tests, highest={m: sorted(c for c in group if max(by, key=lambda q: by[q][c]) == m) for m in SEEDS})
        gap = {c: min(d["history"], d["work"]) - d["together"] for c, d in out["rate_groups"][v].items()}
        one = max(gap, key=gap.get)
        out["offset"][v] = dict(economy=one, **{n: {m: {k: ratio(deletion(m, v, k, folds)[r], label[r]) for k in A.SIZES} for m in SEEDS}
                                                for n, r in (("panel", on), ("without", on & (label != one)))})
    (OUT / "by_economy.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit(__doc__)
    report()
