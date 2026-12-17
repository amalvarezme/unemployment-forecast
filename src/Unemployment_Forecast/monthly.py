"""Colombian national monthly benchmark (J2, E9): one-month triplet, no flow labels.

Ported from `datasets/flow-value-poc/monthly.py`, `study.py` and `rates.py`
(the shared additive residual model) and `matched.py`. The monthly triplet
(participation, employment, unemployment) is the ILOSTAT national series
BA:358, ages 15+, both sexes, not seasonally adjusted. Histories reset at
the survey breaks (2007, 2010 and 2022); a month needs 24 uninterrupted prior
months, otherwise it is absent and never a zero. The economic channels (CPI,
exchange rate, industrial production and the education and vacancy shares)
are the quarterly series *as published*: the last eight quarterly tokens
ending before the origin quarter enter as tokens with availability masks and
are **never interpolated to monthly frequency**.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import os
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch as t
from torch import nn

from . import baselines
from .accounting import ARMS as _ACCOUNTING_ARMS  # noqa: F401  (documented relation)
from .accounting import close, close_torch, gap, reconcile, violation_share

__provenance__ = {
    "revision": "research-concept-hamiltonian-informed-neural-forecasting-of-unemployment-r13.md",
    "sections": ["Data and evaluation"],
    "equations": ["6", "8"],
    "invariants": ["no_interpolation_to_monthly", "break_resets_history"],
}

WORKSPACE = Path(__file__).resolve().parents[4]
RAW = Path(os.environ.get("UNEMPLOYMENT_FORECAST_MONTHLY",
                          WORKSPACE / "datasets/flow-value-poc/monthly_raw"))
CONTEXT = Path(os.environ.get("UNEMPLOYMENT_FORECAST_CONTEXT",
                              WORKSPACE / "datasets/peer-context-pilot"))
PERIOD = 12
HISTORY = 24                      # uninterrupted prior months required
TOKENS = 8                        # quarterly tokens, never interpolated
COLUMNS = ("cpi_yoy", "fx_yoy", "industry_yoy", "advanced_pct", "vacancy_pct")
GROUPS = ("intercept", "rate_history", "quarter", "country", "anchor_move", "availability", *COLUMNS)
SPLITS = {"train": (2007, 2018), "val": (2019, 2021), "test": (2024, 2025)}
SETTINGS = dict(epochs=40, lr=0.005, decay=0.01, hidden=8, seeds=(801, 802, 803, 804, 805))
ARMS = ("free", "exact")
CODES = ("EAP_DWAP", "EMP_DWAP", "UNE_DEAP")


def series(raw=None):
    """Monthly national triplets: {month index: ((P, E, U), break flag)}, hash-verified."""
    raw = Path(raw or RAW)
    panel, breaks = defaultdict(dict), set()
    for record in json.loads((raw / "manifest.json").read_text()):
        blob = gzip.decompress((raw / record["file"]).read_bytes())
        if hashlib.sha256(blob).hexdigest() != record["sha256"]:
            raise ValueError("Monthly snapshot hash mismatch")
        for row in csv.DictReader(io.StringIO(blob.decode("utf-8-sig"))):
            if row["source"] != "BA:358" or row["time"] > "2025M12":
                continue
            if (row["ref_area"], row["sex"], row["classif1"]) != ("COL", "SEX_T", "AGE_YTHADULT_YGE15"):
                raise ValueError("Incompatible survey universe")
            y, m = map(int, row["time"].split("M"))
            month, code = y * 12 + m - 1, row["indicator"][:8]
            if row["obs_status"] == "B":
                breaks.add(month)
            if code in panel[month] or row["obs_status"] not in ("", "B"):
                raise ValueError((month, code))
            panel[month][code] = float(row["obs_value"])
    return {m: (np.array([row[c] for c in CODES]), m in breaks) for m, row in panel.items()}


def quarterly_context(root=None, country="COL"):
    """Published quarterly channels: {quarter index: [value or None per column]}."""
    root = Path(root or CONTEXT)
    out = defaultdict(lambda: [None] * len(COLUMNS))
    for name in ("macro.csv", "labour.csv"):
        with (root / name).open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row["country"] != country:
                    continue
                year, quarter = row["period"].split("Q")
                key = int(year) * 4 + int(quarter) - 1
                for k, column in enumerate(COLUMNS):
                    if column in row and row[column] != "":
                        out[key][k] = float(row[column])
    return dict(out)


def eligible(z, month):
    """A month is scored only after 24 uninterrupted months; otherwise it is absent."""
    return (month in z and not z[month][1] and month - HISTORY in z
            and all(k in z and not z[k][1] for k in range(month - HISTORY + 1, month)))


def tokens(origin, context):
    """Eight quarterly tokens ending before the origin quarter, as published.

    Returns (values [8, channels], masks [8, channels]); token j holds the
    context of quarter `q - 1 - (7 - j) ...`: one raw quarterly value per
    channel and token, scaled and clipped, with mask 1 where it was published.
    Absent values are zero with mask 0. Nothing is averaged or interpolated.
    """
    last = origin // 3                       # quarter index of the last observed month
    values = np.zeros((TOKENS, len(COLUMNS)))
    masks = np.zeros_like(values)
    for j in range(TOKENS):
        quarter = last - (TOKENS - 1 - j)    # token quarters end at the origin's quarter ...
        row = context.get(quarter - 1)       # ... each carrying the context lagged one quarter
        if row is None:
            continue
        for k, (name, value) in enumerate(zip(COLUMNS, row)):
            if value is None:
                continue
            if not np.isfinite(value):
                raise ValueError("Invalid context value")
            center, scale = (25, 25) if name == "advanced_pct" else (0, 10)
            values[j, k] = min(3, max(-3, (value - center) / scale))
            masks[j, k] = 1
    return values, masks


def design(z, months, context):
    """Features, anchors and labels for the given target months (origin = month - 1)."""
    raw, last8, x_ctx = [], [], []
    for m in months:
        segments, _ = baselines.history_segments(z, m - 1)
        raw.append(baselines.sarima_regression(z, m, PERIOD, min_length=HISTORY))
        last8.append(segments[-1][-TOKENS:])
        x_ctx.append(tokens(m - 1, context))
    raw, last8 = np.array(raw), np.array(last8)
    b = close(raw, raw[:, 2])
    n = len(months)
    x = np.zeros((n, len(GROUPS), 40))
    x[:, 0, 0] = 1
    x[:, 1, :24] = np.clip((last8 - b[:, None]).reshape(n, 24) / 5, -3, 3)
    x[np.arange(n), 2, np.array(months) % 12] = 1
    x[:, 4, :3] = np.clip((b - last8[:, -1]) / 5, -3, 3)
    x[:, 5, :] = np.stack([c[1] for c in x_ctx]).reshape(n, 40)
    x[:, 6:, :8] = np.stack([c[0] for c in x_ctx]).transpose(0, 2, 1)
    return x, b, raw


def splits(z, context=None):
    """Training, validation and development-test sets: dicts of keys, x, b, raw, y, w, seasonal."""
    context = {} if context is None else context
    out = []
    for first, last in SPLITS.values():
        months = [m for m in range(first * 12, (last + 1) * 12) if eligible(z, m)]
        if not months:
            raise ValueError("no eligible month in the split")
        x, b, raw = design(z, months, context)
        out.append(dict(keys=months, x=x, b=b, raw=raw, y=np.array([z[m][0] for m in months]),
                        w=np.ones(len(months)) / len(months),
                        seasonal=np.array([baselines.seasonal_persistence(z, m, PERIOD) for m in months])))
    return out


class Additive(nn.Module):
    """One shared additive residual head over the input groups; identical start for every arm."""

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Linear(40, SETTINGS["hidden"], bias=False), nn.Tanh(),
                          nn.Linear(SETTINGS["hidden"], 3, bias=False)) for _ in GROUPS)
        for layer in self.layers:
            nn.init.normal_(layer[-1].weight, std=.01)

    def forward(self, z, b, arm):
        terms = t.stack([layer(z[:, j]) for j, layer in enumerate(self.layers)], 1)
        raw = b + terms.sum(1)
        if arm == "free":
            return raw.clamp(0, 100), terms
        # Exact training: the fixed-U projection of P and E sits inside the loss.
        u = raw[:, 2].clamp(0, 100)
        a = 1 - u / 100
        p = ((raw[:, 0] + a * raw[:, 1]) / (1 + a.square())).clamp(0, 100)
        return t.stack([p, a * p, u], 1), terms


def fit(train, val, blind, seed, arm, epochs=SETTINGS["epochs"], keep=None, *, channels=False):
    """Full-batch AdamW; the validation triplet MSE selects the earliest best epoch.

    `keep`, when a list, receives the selected model so its weights can be
    stored; it does not change the fit. Optional channel logs use the same
    weighted errors as the scalar loss, without changing optimization.
    """
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    with t.random.fork_rng(devices=[]):
        t.random.default_generator.manual_seed(seed)
        model = Additive().double()
    optimizer = t.optim.AdamW(model.parameters(), lr=SETTINGS["lr"], weight_decay=SETTINGS["decay"])
    tz, tb = (t.as_tensor(train[k], dtype=t.float64) for k in ("x", "b"))
    vz, vb = (t.as_tensor(val[k], dtype=t.float64) for k in ("x", "b"))
    y, w = t.as_tensor(train["y"]), t.as_tensor(train["w"])
    vy, vw = t.as_tensor(val["y"]), t.as_tensor(val["w"])
    log, best, state, chosen = [], float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        pred, _ = model(tz, tb, arm)
        errors = (pred - y).square()
        objective = w @ errors.mean(1)
        objective.backward()
        optimizer.step()
        with t.no_grad():
            validation = (model(vz, vb, arm)[0] - vy).square()
            value = (vw @ validation.mean(1)).item()
        if not np.isfinite([value, objective.item()]).all():
            raise ValueError("Nonfinite objective")
        log.append(dict(epoch=epoch, loss=objective.item(), val_loss=value, selected=False))
        if channels:
            for key, terms in (("loss", w @ errors.detach()), ("val_loss", vw @ validation)):
                log[-1].update({f"{key}_{c}": float(v) for c, v in zip("PEU", terms)})
        if value < best:
            best, chosen, state = value, epoch, deepcopy(model.state_dict())
    log[chosen - 1]["selected"] = True
    model.load_state_dict(state)
    if keep is not None:
        keep.append(model)
    with t.no_grad():
        out, terms = model(t.as_tensor(blind["x"], dtype=t.float64), t.as_tensor(blind["b"], dtype=t.float64), arm)
    return out.numpy(), terms.numpy(), log


def _references(preds, split):
    preds["regression"] = [split["raw"]]
    preds["protected"] = [split["b"]]
    preds["prior_year"] = [split["seasonal"]]


def run(z, context, seeds=SETTINGS["seeds"], epochs=SETTINGS["epochs"], development=False, models=None,
        *, channels=False, run_fit=None):
    """All E9 forecasts from the same fitted free network, plus the references.

    Returns forecasts [methods -> list per seed of (n, 3)], per-epoch logs and the
    ordered test months. Post-processing is applied to the stored free forecast.
    `development=True` also returns the same fitted networks' forecasts on the
    training and validation months (`development`, `development_months`,
    `development_y`), for design power; `models`, a list, receives
    (arm, seed, model) per fit. Set channels=True for per-rate training and validation losses.
    Optional `run_fit(arm, seed, call)` wraps each training call synchronously and
    returns its result (prediction, selected model and labeled epoch log).
    """
    train, val, test = splits(z, context)
    blind = {k: test[k] for k in ("x", "b")}
    preds, dev = defaultdict(list), defaultdict(list)
    logs = []
    for arm in ARMS:
        for seed in seeds:
            def fit_once():
                keep = [] if development or models is not None or run_fit is not None else None
                pred, _, log = fit(train, val, blind, seed, arm, epochs, keep=keep, channels=channels)
                return dict(prediction=pred, model=keep[0] if keep else None,
                            log=[dict(arm=arm, seed=seed, **row) for row in log])

            result = fit_once() if run_fit is None else run_fit(arm, seed, fit_once)
            pred, model = result["prediction"], result["model"]
            logs.extend(result["log"])
            preds[arm].append(pred)
            if arm == "free":
                preds["post"].append(reconcile(pred))
                preds["fixed_free"].append(close(pred, pred[:, 2]))
            if models is not None:
                models.append((arm, seed, model))
            if development:
                with t.no_grad():
                    values = [model(t.as_tensor(s["x"], dtype=t.float64), t.as_tensor(s["b"], dtype=t.float64),
                                    arm)[0].numpy() for s in (train, val)]
                dev[arm].append(np.concatenate(values))
                if arm == "free":
                    dev["post"].append(reconcile(dev[arm][-1]))
    _references(preds, test)
    out = dict(forecasts=dict(preds), logs=logs, months=test["keys"], y=test["y"], train=train, val=val)
    if development:
        joined = {k: np.concatenate([train[k], val[k]]) for k in ("raw", "b", "seasonal", "y")}
        _references(dev, joined)
        out.update(development=dict(dev), development_months=list(train["keys"]) + list(val["keys"]),
                   development_y=joined["y"])
    return out


def score(forecasts, y):
    """MAEs, mean identity gap and violation share per method (seed-averaged)."""
    rows = []
    for method, matrices in forecasts.items():
        x = np.asarray(matrices)
        error = np.abs(x - y)
        rows.append(dict(method=method, months=x.shape[1], mae_u=float(error[:, :, 2].mean()),
                         mae_p=float(error[:, :, 0].mean()), mae_e=float(error[:, :, 1].mean()),
                         mean_gap=float(gap(x).mean()), violation_share=float(np.mean([violation_share(m) for m in x]))))
    return rows


def mask_only(split):
    """Matched control (matched.py): drop the economic values, keep masks, loss and head."""
    x = split["x"].copy()
    x[:, 6:, :] = 0
    return dict(split, x=x)


def month_label(m):
    return f"{m // 12}-{1 + m % 12:02d}"
