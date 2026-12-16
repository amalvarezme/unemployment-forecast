"""Quarterly linked releases, history windows and publication masks.

Ported from the research adapters `datasets/ia-hln-v3/releases.py` and the mask
construction of `datasets/ia-hln-v4/joint.py`. Only the loader's path handling
changed: the source is a parameter, never a module-level side effect.

Timing (proposal, "Observation and timing" and "Data and evaluation"): for a
target quarter `q` the structural encoder sees three completed tables through
`q-2`; the table into `q-1` is the object of disclosure and may be masked; the
table into `q` is used for scoring only. A cell that a release did not publish
is NaN, never zero.
"""

from __future__ import annotations

import csv
import gzip
import os
from collections import defaultdict
from math import isfinite
from pathlib import Path

import numpy as np
import torch

__provenance__ = {
    "revision": "research-concept-hamiltonian-informed-neural-forecasting-of-unemployment-r13.md",
    "sections": ["Model", "Data and evaluation"],
    "equations": ["1"],
    "invariants": ["history_ends_before_masked_release", "absent_not_zero"],
}

#: Frozen Eurostat extract (workspace layout); override with the environment
#: variable or the `source` argument when the target is cloned elsewhere.
SOURCE = Path(os.environ.get(
    "UNEMPLOYMENT_FORECAST_RELEASES",
    Path(__file__).resolve().parents[4] / "datasets/international-labour-flows/cells.csv.gz"))
STATES = "EUI"
CELL_ORDER = tuple(a + b for a in STATES for b in STATES)
#: The frozen 20-economy cohort; future availability never reselects peers.
PEERS = frozenset("AUT BEL CHE CYP CZE DEU FIN GRC HUN ITA LTU NLD NOR POL PRT ROU SRB SVN SWE TUR".split())
SPLITS = {"train": (2015 * 4, 2021 * 4), "val": (2021 * 4, 2023 * 4),
          "test": (2023 * 4, 2026 * 4), "later": (2026 * 4, 2026 * 4 + 3)}
SCOPE = ("Eurostat", "Q", "NSA", "thousands", "15-74")
#: Last pre-2015 target quarter used for the 28 publication templates.
TEMPLATE_BEFORE = 2015 * 4


def load(source=None):
    """Return (clean, partial) tables in thousands keyed by (country, quarter index).

    `clean` holds complete, unflagged 3x3 float64 tables with positive row sums.
    `partial` holds genuine gaps: at least one cell observed, every missing cell
    carrying the low-reliability flag and every observed cell unflagged. A
    missing cell is NaN; an observed zero stays 0.0.
    """
    grouped = defaultdict(dict)
    with gzip.open(Path(source or SOURCE), "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if tuple(row[k] for k in ("provider", "frequency", "adjustment", "unit", "age")) != SCOPE:
                continue
            year, quarter = row["period"].split("-Q")
            if quarter not in {"1", "2", "3", "4"}:
                raise ValueError(f"Invalid quarter: {row['period']}")
            key = row["country"], int(year) * 4 + int(quarter) - 1
            cell = row["origin"] + row["destination"]
            raw = row["value"]
            value = float(raw) if raw != "" else None
            if (cell not in CELL_ORDER or cell in grouped[key]
                    or (value is not None and (not isfinite(value) or value < 0))):
                raise ValueError(f"Invalid source cell: {key} {cell} {raw!r}")
            grouped[key][cell] = value, row["flag"]
    clean, partial = {}, {}
    for key, group in grouped.items():
        if len(group) != 9:
            raise ValueError(f"Incomplete source grid: {key}")
        cells = [group[cell] for cell in CELL_ORDER]
        observed = sum(value is not None for value, _ in cells)
        if observed == 9 and all(flag == "" for _, flag in cells):
            table = np.array([value for value, _ in cells], dtype=np.float64).reshape(3, 3)
            if (table.sum(axis=1) > 0).all():
                clean[key] = table
        elif 0 < observed < 9 and all(flag == ("u" if value is None else "") for value, flag in cells):
            partial[key] = np.array([np.nan if value is None else value for value, _ in cells],
                                    dtype=np.float64).reshape(3, 3)
    return clean, partial


def windows(clean, partial):
    """Select target keys by split; the target and the disclosed table are never lags.

    A target `q` needs complete tables at q-4, q-3 and q-2 and a complete table
    at q-1 (the object of disclosure). `natural` instead requires the q-1 table
    to be a genuine partial release.
    """
    parts = {name: [] for name in (*SPLITS, "natural")}
    for country, q in sorted(clean):
        if q < SPLITS["train"][0]:
            continue
        if not all((country, lag) in clean for lag in range(q - 4, q - 1)):
            continue
        previous = country, q - 1
        if previous in clean and country in PEERS:
            for name, (first, end) in SPLITS.items():
                if first <= q < end:
                    parts[name].append((country, q))
                    break
        if q >= SPLITS["test"][0] and previous in partial:
            parts["natural"].append((country, q))
    return parts


def history(clean, keys):
    """Complete tables at lags 4, 3 and 2 before each target: shape [n, 3, 3, 3]."""
    return np.array([[clean[c, q - lag] for lag in (4, 3, 2)] for c, q in keys])


def examples(clean, partial, keys):
    """Return (history [n,3,3,3], disclosed table [n,3,3], realised linked rates [n,3]).

    The disclosed table is the q-1 release (complete or partial). The rates are
    those of the table into q, used for scoring only.
    """
    h = history(clean, keys)
    v = np.array([clean[c, q - 1] if (c, q - 1) in clean else partial[c, q - 1] for c, q in keys])
    y = linked_rates(torch.tensor(np.array([clean[k] for k in keys])))
    return h, v, y


def linked_rates(tables):
    """Participation, employment and unemployment percent of the destination margin."""
    e, u, i = tables.sum(-2).unbind(-1)
    p = 100 * (e + u) / (e + u + i)
    return torch.stack((p, 100 * e / (e + u + i), 100 * u / (e + u)), -1)


def bank(partial):
    """The pre-2015 publication templates (hidden-cell masks), with multiplicity."""
    return np.array([np.isnan(partial[k]) for k in sorted(partial) if k[1] < TEMPLATE_BEFORE])


def hide_pattern(templates, n, mode):
    """Boolean hide masks shaped [n, m, 3, 3] for a release mode.

    `partial` applies every template to every window, `fit` cycles one
    template per window next to the complete release, `full` and `natural`
    hide nothing and `none` hides every cell.
    """
    none = np.zeros((n, 3, 3), dtype=bool)
    if mode == "partial":
        return np.broadcast_to(templates, (n, *templates.shape))
    if mode == "fit":
        return np.stack([none, templates[np.arange(n) % len(templates)]], 1)
    if mode in ("full", "natural"):
        return none[:, None]
    if mode == "none":
        return (~none)[:, None]
    raise ValueError(mode)


def mask_release(disclosed, hide):
    """Replace hidden cells with NaN. The values behind the mask are discarded."""
    return np.where(np.asarray(hide, dtype=bool), np.nan, disclosed)
