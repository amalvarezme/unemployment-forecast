"""Comparator families beside the frozen forecasters (exploratory, protocol v18): per-country SARIMA iterated to four
quarters, pooled gradient boosting, and the pooled LSTNet that also knows the economy.

All three read the frozen samples, labels, folds and seeds of `heldout.pipeline`. A target of 2023 or later is
scored only after the protocol that declares them is published.

Usage: python -m Unemployment_Forecast.families fold YEAR OUT     (development years need no protocol)
"""
from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

import numpy as np

from . import baselines
from . import heldout as H

PROTOCOL_FILE = H.ROOT / "experiments" / "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v18.md"
FIRST_HELDOUT = 2023
SARIMA, BOOSTING, COUNTRY_LSTNET = "SARIMA, per country", "gradient boosting (pooled)", "LSTNet + country (pooled)"
BOOST = dict(learning_rate=.05, max_iter=200, min_samples_leaf=20, random_state=0)
TRIPLET = ("part15", "emp15", "une15")
PERIOD, MIN_LENGTH = 4, 8
FRESH, FRESH_CUTOFF = 2026, 2026 * 4 + 3        # targets 2026 Q1 to Q3


def require_protocol(year: int) -> None:
    if year >= FIRST_HELDOUT and not Path(PROTOCOL_FILE).exists():
        raise SystemExit(f"V18_GATE: {Path(PROTOCOL_FILE).name} does not exist; no new comparator is scored on "
                         f"{FIRST_HELDOUT} or later before it is published")


def cutoff_of(year: int) -> int:
    """First quarter no target may reach: the development window, the test window, or 2026 Q4 for the fold of 2026."""
    return 4 * FIRST_HELDOUT if year < FIRST_HELDOUT else FRESH_CUTOFF if year == FRESH else H.WINDOW[1]


# ---------------------------------------------------------------- SARIMA

def country_series(panel, country, origin):
    """(participation, employment, unemployment) and break flag of every complete quarter up to the origin."""
    out = {}
    for (c, q), r in panel.items():
        if c == country and q <= origin:
            row = np.array([r[k] for k in TRIPLET])
            if not np.isnan(row).any():
                out[q] = (row, bool(r["brk"]))
    return out


def sarima_path(series, origin, steps=4, trace=None):
    """Unemployment one to `steps` quarters ahead. The regressors of a target are dated four quarters before it, so up to
    four quarters ahead they are observed at the origin; the autoregressive errors use the model's own earlier steps.
    A list given as `trace` receives the unemployment equation of each step."""
    series, out = {q: v for q, v in series.items() if q <= origin}, np.full(steps, np.nan)
    if origin not in series:
        return out
    for h in range(1, steps + 1):
        equations = None if trace is None else []
        try:
            row = baselines.sarima_regression(series, origin + h, PERIOD, min_length=MIN_LENGTH, trace=equations)
        except (ValueError, KeyError, IndexError):
            break
        out[h - 1] = row[2]
        if trace is not None:
            trace.append(equations[2])
        series[origin + h] = (row, False)
    return out


# ---------------------------------------------------------------- pooled gradient boosting

def boosting_design(ns, d, idx, stats, horizon):
    """The pooled ridge's inputs (18 standardized series over eight quarters, masks, season, economy) and the season of
    the target."""
    F, _ = ns.m.ridge_features(d, idx, stats, ns.sz.KIND)
    return np.c_[F, np.eye(4)[(d["season0"][idx] + horizon) % 4]]


def fit_boosting(ns, d, tr, y_tr, stats):
    """One model per horizon, with the networks' weight by economy and fixed settings: nothing is tuned."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    w = 1. / ns.sz.scales(d, tr, y_tr)[d["country"][tr]] ** 2
    models = []
    for j, h in enumerate(ns.m.H):
        ok = ~np.isnan(y_tr[tr, j])
        X = boosting_design(ns, d, tr, stats, h)[ok]
        models.append(HistGradientBoostingRegressor(**BOOST).fit(X, y_tr[tr][ok, j], w[ok] / w.mean()))
    return models


def predict_boosting(ns, d, ev, stats, models):
    return np.stack([g.predict(boosting_design(ns, d, ev, stats, h)) for g, h in zip(models, ns.m.H)], 1)


# ---------------------------------------------------------------- LSTNet that knows the economy

def country_lstnet(ns, n_in, n_flat, W0):
    """PSANH's network without its seasonal term: the LSTNet core and highway with the economy and group embeddings."""
    class CountryLSTNet(ns.arch.ArchNet):
        def forward_all(self, z, flat, country, group, season0, slot=None, n_slots=None):
            h = self.encode(z)
            return self.ar(z[:, -ns.lstnet.HW:, 0]) + self.head(
                ns.torch.cat([h, self.country(country), self.group(group)], 1))

        def penalty(self):
            return ns.torch.zeros(())
    return CountryLSTNet(n_in, n_flat, W0, *ns.arch.ARMS[ns.final.ARM])


def fit_country_lstnet(ns, d, tr, y_tr, va, y_va, stats, seed, W0, epochs):
    """Trained as the pooled LSTNet: same loss by economy, no pandemic weight; the embeddings are shrunk as in PSANH."""
    t = ns.torch
    t.manual_seed(seed)
    a = ns.ph.tensors(d, tr, stats, y_tr)
    net = country_lstnet(ns, a[0].shape[-1], a[1].shape[-1], W0)
    # PSANH's country embedding starts at zero under a zero head, where neither has a gradient, and never trains; here
    # it starts from normal draws, like the group embedding, so that the comparator does know the economy.
    with t.no_grad():
        net.country.weight.normal_(generator=t.Generator().manual_seed(seed))
        net.country.weight[0] = 0.
    w = t.tensor(1. / ns.sz.scales(d, tr, y_tr)[d["country"][tr]] ** 2, dtype=t.float32)
    w = w / w.mean()
    opt = t.optim.AdamW(net.parameters(), lr=.005, weight_decay=.01)
    b = ns.ph.tensors(d, va, stats, y_va) if va is not None else None
    ok = ~t.isnan(a[7])
    best, chosen = np.inf, epochs
    for ep in range(1, epochs + 1):
        net.train()
        opt.zero_grad()
        e = net.forward_all(*a[:7]) - t.nan_to_num(a[7])
        loss = ((e.square() * ok).sum(1) * w).sum() / ok.sum() + .01 * net.country.weight.square().mean()
        loss.backward()
        opt.step()
        if b is not None:
            net.eval()
            with t.no_grad():
                s = ns.m.masked_mae(net.forward_all(*b[:7]), b[7]).item()
            if s < best:
                best, chosen = s, ep
    net.eval()
    return net, chosen


# ---------------------------------------------------------------- one fold

def fold(year: int, out: Path, ns=None) -> dict:
    """Every horizon of every origin the fold evaluates, for the three comparators; one file, written once."""
    require_protocol(year)
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    ns = ns or H.pipeline(cutoff_of(year))
    m, sz, t = ns.m, ns.sz, ns.torch
    d, panel, n = sz.prepare(), m.load(), None
    n = len(d["y"])
    tr = np.array([k for k in range(n) if d["keys"][k][1] + 1 < 4 * year])
    itr = np.array([k for k in range(n) if d["keys"][k][1] + 1 < 4 * (year - 1)])
    (y_tr, y_ev), (y_in, y_iv) = sz.labels(d, year), sz.labels(d, year - 1)
    ev = np.array([k for k in range(n) if (~np.isnan(y_ev[k])).any()])
    iva = np.array([k for k in range(n) if (~np.isnan(y_iv[k])).any()])
    stats, istats = m.fit_stats(d, tr), m.fit_stats(d, itr)
    W = np.zeros((m.ridge_features(d, tr, stats, sz.KIND)[0].shape[1], len(m.H)))      # the highway replaces the ridge start
    pred = {(SARIMA, 0): np.stack([sarima_path(country_series(panel, *d["keys"][k]), d["keys"][k][1]) for k in ev])
            - d["base"][ev][:, None],
            (BOOSTING, 0): predict_boosting(ns, d, ev, stats, fit_boosting(ns, d, tr, y_tr, stats))}
    b, epochs = ns.ph.tensors(d, ev, stats, d["y"]), {}
    for seed in m.SEEDS:
        _, epochs[seed] = fit_country_lstnet(ns, d, itr, y_in, iva, y_iv, istats, seed, W, 300)
        net, _ = fit_country_lstnet(ns, d, tr, y_tr, None, None, stats, seed, W, epochs[seed])
        with t.no_grad():
            pred[COUNTRY_LSTNET, seed] = net.forward_all(*b[:7]).numpy().astype(float)
    rows = []
    for (model, seed), p in pred.items():
        for i, k in enumerate(ev):
            c, o = d["keys"][k]
            for j, h in enumerate(m.H):
                if not np.isnan(p[i, j]):
                    y = d["y"][k, j]
                    rows.append(dict(fold=year, scored=int(not np.isnan(y_ev[k, j])), model=model, seed=seed, country=c,
                                     group=m.s.GROUP[c], origin=o, h=h,
                                     y="" if np.isnan(y) else round(float(y + d["base"][k]), 4),
                                     pred=round(float(p[i, j] + d["base"][k]), 4)))
    out.mkdir(parents=True)
    H.write_csv(out / "predictions.csv", rows)
    path = Path(PROTOCOL_FILE)
    run = dict(fold=year, boosting=BOOST, epochs={str(k): v for k, v in epochs.items()}, git=H.git_state(),
               module=H.sha256(Path(__file__)), protocol=path.name if path.exists() else None,
               protocol_sha256=H.sha256(path) if path.exists() else None,
               finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    (out / "run.json").write_text(json.dumps(run, indent=1) + "\n")
    return run


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "fold":
        raise SystemExit(__doc__)
    print(json.dumps(fold(int(sys.argv[2]), Path(sys.argv[3]))["epochs"]))
