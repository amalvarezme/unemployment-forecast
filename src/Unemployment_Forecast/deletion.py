"""Deletion test of the exact group Shapley attribution on the held-out folds (exploratory, no claim).

For every held-out forecast (cell, horizon, seed) the nine input groups are ranked by absolute Shapley value.
Removing the top k groups through the network's own masks is compared with removing every other choice of k
groups: a faithful ranking changes the forecast more. Stored checkpoints only; nothing is trained.
"""
import itertools
import json
import math

import numpy as np

SIZES = (1, 2, 3)


def shapley_from_values(v, n_g):
    """Exact Shapley values from the full table of coalition values {sorted tuple: array [n, horizons]}."""
    phi = np.zeros((n_g,) + v[()].shape)
    for i in range(n_g):
        rest = [j for j in range(n_g) if j != i]
        for r in range(n_g):
            w = math.factorial(r) * math.factorial(n_g - r - 1) / math.factorial(n_g)
            for S in itertools.combinations(rest, r):
                phi[i] += w * (v[tuple(sorted(S + (i,)))] - v[S])
    return phi


def deletion(v, phi, k):
    """Absolute forecast change when the k groups of largest |phi| are removed, and its mean over all other
    choices of k groups; both arrays have the shape of one coalition value."""
    n_g = len(phi)
    full = tuple(range(n_g))
    sets = list(itertools.combinations(full, k))
    change = np.stack([np.abs(v[full] - v[tuple(j for j in full if j not in S)]) for S in sets])
    order = np.argsort(-np.abs(phi), axis=0, kind="stable")[:k]
    index = {S: i for i, S in enumerate(sets)}
    pick = np.apply_along_axis(lambda o: index[tuple(sorted(o))], 0, order)
    top = np.take_along_axis(change, pick[None], 0)[0]
    return top, (change.sum(0) - top) / (len(sets) - 1)


def run():
    from . import heldout as H
    ns = H.pipeline(H.WINDOW[1])
    d, parts = ns.sz.prepare(), []
    n_g = len(ns.ph.NAMES)
    for year in H.FOLDS:
        s = ns.final.setup(d, year)
        a = ns.ph.tensors(d, s["ev"], s["stats"], d["y"])
        state = ns.torch.load(H.RESULTS / "runs" / str(year) / "checkpoints.pt")
        stored = np.load(H.RESULTS / "runs" / str(year) / "unrounded.npz")
        for seed in ns.m.SEEDS:
            key = f"hybrid|{ns.final.ARM}|data|{seed}"
            net = ns.arch.ArchNet(a[0].shape[-1], a[1].shape[-1], s["W"], *ns.arch.ARMS[ns.final.ARM])
            net.load_state_dict(state[key])
            net.eval()
            v = {S: ns.ph.coalition_value(net, d, s["ev"], s["stats"], set(S)).astype(np.float64)
                 for r in range(n_g + 1) for S in itertools.combinations(range(n_g), r)}
            same = np.abs(v[tuple(range(n_g))] + d["base"][s["ev"]][:, None] - stored[key]).max()
            assert same < 1e-5, f"fold {year} seed {seed}: checkpoint does not reproduce the stored forecast ({same})"
            phi, ok = shapley_from_values(v, n_g), ~np.isnan(s["y_ev"][s["ev"]])
            country = np.array([d["keys"][i][0] for i in s["ev"]])
            for k in SIZES:
                top, other = deletion(v, phi, k)
                for j, h in enumerate(ns.m.H):
                    parts += [(k, h, c, t, o) for c, t, o in zip(country[ok[:, j]], top[ok[:, j], j], other[ok[:, j], j])]
    out, rng_names = [], sorted({p[2] for p in parts})
    for k in SIZES:
        for h in list(ns.m.H) + ["all"]:
            sel = [p for p in parts if p[0] == k and (h == "all" or p[1] == h)]
            t, o = np.array([p[3] for p in sel]), np.array([p[4] for p in sel])
            by = {c: np.array([(p[3], p[4]) for p in sel if p[2] == c]) for c in rng_names}
            rng, draws = np.random.default_rng(0), []
            for _ in range(2000):
                x = np.concatenate([by[c] for c in rng.choice(rng_names, len(rng_names))])
                draws.append(x[:, 0].mean() / x[:, 1].mean())
            lo, hi = np.quantile(draws, [.025, .975])
            out.append(dict(k=k, h=h, n=len(sel), top=round(t.mean(), 4), other=round(o.mean(), 4),
                            ratio=round(t.mean() / o.mean(), 3), ratio_low=round(lo, 3), ratio_high=round(hi, 3),
                            share_top_larger=round(float((t > o).mean()), 4)))
    (H.RESULTS / "deletion.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    for row in run():
        print(row)
