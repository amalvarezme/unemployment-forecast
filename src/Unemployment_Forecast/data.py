"""Expanding retrospective E1 windows and resolved training targets."""

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v03.md",
    "sections": ["E1"],
    "experiments": ["E1"],
    "invariants": ['expanding_cutoff_masks'],
}

import csv
import math
from pathlib import Path

import numpy as np
import torch

HISTORY = 6


def ordinal(label):
    """Native calendar arithmetic; never approximate quarters with days."""
    year, part = label.split("-")
    quarterly = part.startswith("Q")
    period = int(part.removeprefix("Q"))
    base = 4 if quarterly else 12
    if not 1 <= period <= base:
        raise ValueError(f"invalid period {label}")
    return int(year)*base + period-1


def _read(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)


def window(root, track, iso, origin):
    """Use verified enrollment keys. The first history start and MASE scale never slide."""
    root = Path(root)
    keys = [k for k in _read(root/"temporal/enrollment/keys.csv")
            if k["scenario"] == track and k["iso"] == iso and k["variant"] == "price_check"]
    return _build(keys, track, iso, origin, _panel(root), 0)


def _panel(root):
    rows = {}
    for path in (root/"panel.csv", root/"expanded/additional_series.csv"):
        if not path.exists() and path.parent.name == "expanded":
            continue
        for row in _read(path):
            series = rows.setdefault(row["series"], {})
            index = ordinal(row["period"])
            if index in series:
                raise ValueError("duplicate period")
            series[index] = row
    return rows


def _build(keys, track, iso, origin, panel, delay):
    selected = sorted((k for k in keys if k["origin"] == origin),
                      key=lambda k: int(k["horizon_periods"]))
    monthly = track == "COL-M"
    season = 12 if monthly else 4
    leads = tuple(int(k["horizon_periods"]) for k in selected)
    if leads != ((6, 9, 12) if monthly else (2, 3, 4)):
        raise ValueError("missing or duplicate enrolled horizons")
    key = selected[0]
    series, price = key["series"], key["price_column"]
    if any(k["series"] != series or k["price_column"] != price or ordinal(k["cutoff"]) != ordinal(k["origin"])-delay
           for k in keys):
        raise ValueError("inconsistent cutoff or series")
    dates = [k["target"] for k in selected]
    hi = ordinal(key["cutoff"])
    horizons = leads
    leads = tuple(h+delay for h in horizons)
    if any(ordinal(d) != hi+h for d, h in zip(dates, leads)):
        raise ValueError("incorrect target alignment")
    start = min(k["start"] for k in keys)
    lo = ordinal(start)
    prefix = ordinal(min(k["cutoff"] for k in keys))-lo+1
    if prefix < 4*season:
        raise ValueError("short initial prefix")
    rows = panel[series]
    if any(t not in rows for t in range(lo, hi+1)):
        raise ValueError("gap in training history")
    raw = np.array([[float(rows[t][c]) for c in ("unemployment_pct", price, "gem_fx_lcu_usd")]
                    for t in range(lo, hi+1)], dtype=np.float64)
    z, constant = standardize(raw)
    scale = float(np.abs(raw[season:prefix, 0] - raw[:prefix-season, 0]).mean())
    targets = [float(rows[hi+h]["unemployment_pct"]) for h in leads]
    if not all(map(math.isfinite, targets)):
        raise ValueError("missing evaluation target")
    return dict(track=track, iso=iso, series=series, origin=origin, start=start, cutoff=key["cutoff"],
                variant=key["variant"], horizons=horizons,
                periods=len(z), constant=constant, z=torch.from_numpy(z), raw=raw, dates=dates,
                targets=targets, leads=leads, scale=scale or None,
                nonoverlap_subset=key["nonoverlap_subset"] == "True")


def standardize(values):
    if not np.isfinite(values).all():
        raise ValueError("nonfinite input")
    constant = np.ptp(values, axis=0) == 0
    z = (values-values.mean(0))/np.where(constant, 1., values.std(0))
    z[:, constant] = 0.
    return z, constant.tolist()


def examples(z, leads):
    """Channel-major histories; keep recent anchors for resolved shorter leads."""
    n = len(z)
    if n < HISTORY + max(leads):
        raise ValueError("no resolved example for longest lead")
    anchors = range(HISTORY-1, n-min(leads))
    history = torch.stack([z[a-HISTORY+1:a+1].T.reshape(-1) for a in anchors])
    drivers = torch.stack([z[a, 1:].expand(max(leads), 2) for a in anchors])
    target = z.new_full((len(anchors), len(leads)), float("nan"))
    for j, h in enumerate(leads):
        resolved = z[HISTORY-1+h:, 0]
        target[:len(resolved), j] = resolved
    return history, drivers, target


def calendar(root):
    """Build v01 country-origin cases from locked primary and delayed calendars."""
    root = Path(root)
    panel = _panel(root)
    groups = {}
    primary = list(_read(root/"temporal/enrollment/keys.csv"))
    enrolled = {(k["scenario"], k["iso"]): (k["series"], k["price_column"]) for k in primary}
    delays = {"price_check": 0, "lag1": 1, "lag2": 2}
    expected = {"price_check": (84, 68, 54), "lag1": (84, 64, 48), "lag2": (83, 60, 42)}
    tracks = ("COL-M", "four-Q", "six-Q")
    for key in primary:
        groups.setdefault(("price_check", key["scenario"], key["iso"]), []).append(key)
    for row in _read(root/"temporal/windows.csv"):
        track, iso, variant = row["scenario"], row["iso"], row["variant"]
        if track not in tracks or variant not in ("lag1", "lag2"):
            continue
        if enrolled.get((track, iso)) != (row["series"],row["price_column"]):
            raise ValueError("delayed calendar changes the enrolled input definition")
        row["horizon_periods"] = int(row["months"]) // (1 if track=="COL-M" else 3)
        groups.setdefault((variant, track, iso), []).append(row)
    for variant, counts in expected.items():
        for track, count in zip(tracks, counts, strict=True):
            by_country = {i:k for (v,t,i),k in groups.items() if (v,t)==(variant,track)}
            calendars = {tuple(sorted({k["origin"] for k in keys})) for keys in by_country.values()}
            if len(calendars) != 1:
                raise ValueError("unmatched country calendars")
            origins = calendars.pop()
            if len(origins)*len(by_country) != count:
                raise ValueError("unexpected support")
            if len(origins) < (24 if track=="COL-M" else 8):
                if (variant,track) != ("lag2","six-Q"):
                    raise ValueError("insufficient support")
                continue
            for iso, keys in sorted(by_country.items()):
                for origin in origins:
                    yield _build(keys, track, iso, origin, panel, delays[variant])
