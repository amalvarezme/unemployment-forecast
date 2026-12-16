"""Seeded synthetic fixtures shared by the tests: no network, no repository data."""

from __future__ import annotations

import csv
import gzip
from pathlib import Path

import numpy as np

CELLS = [a + b for a in "EUI" for b in "EUI"]
FIRST, LAST = 2013 * 4, 2026 * 4 + 2
#: Pre-2015 publication templates written for BEL (cells that were not published).
TEMPLATE_CELLS = [("EU",), ("IU",), ("EU", "IU"), ("EI", "UI"), ("UE",), ("EI",)]


def tables(seed=0, countries=("AUT", "BEL", "ZZZ")):
    """Complete synthetic E/U/I tables, thousands, positive and slowly moving."""
    rng = np.random.default_rng(seed)
    # A clear clockwise E->U->I->E circulation: net edges of about 22, 19 and 12.
    base = np.array([[400., 30, 10], [8, 20, 25], [22, 6, 300]])
    out = {}
    for c, scale in zip(countries, (1., 2.5, .7)):
        level = rng.uniform(.9, 1.1)
        for q in range(FIRST, LAST + 1):
            level *= 1 + .002 * rng.normal()
            out[c, q] = scale * level * base * (1 + .004 * rng.normal(size=(3, 3))) + .5
    return out


def write_source(path, seed=0, gaps=None):
    """Write the gz CSV in the research extract's schema; returns (full, gaps).

    `gaps` maps (country, quarter) to the cells left unpublished and flagged.
    The default gaps are the BEL templates in 2013 and one genuine AUT gap.
    """
    full = tables(seed)
    if gaps is None:
        gaps = {("BEL", FIRST + i): set(cells) for i, cells in enumerate(TEMPLATE_CELLS)}
        gaps[("AUT", 2024 * 4 + 1)] = {"EU"}
    path = Path(path)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["provider", "frequency", "adjustment", "unit", "age", "period",
                         "country", "origin", "destination", "value", "flag"])
        for (country, q), table in sorted(full.items()):
            for cell, value in zip(CELLS, table.ravel()):
                missing = cell in gaps.get((country, q), ())
                writer.writerow(["Eurostat", "Q", "NSA", "thousands", "15-74",
                                 f"{q // 4}-Q{q % 4 + 1}", country, cell[0], cell[1],
                                 "" if missing else repr(float(value)), "u" if missing else ""])
    return full, gaps
