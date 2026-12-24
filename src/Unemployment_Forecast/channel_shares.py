"""Attribution shares of the input groups (nine without GDP growth, ten with it) read by economic channel.

A share table has one row per input group and one column per horizon. The seasonal shift cancels at four quarters
by construction, so country identity is also removed and the other shares renormalised, to see how much of the
difference between horizons is left without it. Only the input of protocol v15 (GDP growth) measures aggregate
demand; its channel appears only in a table that holds it.
"""
from __future__ import annotations

import numpy as np

COUNTRY = "country identity"
#: the tenth input group of protocol v15 (GDP growth), read as its own channel only where a table holds it
DEMAND = ("Aggregate demand", ("GDP growth",))

CHANNELS = (
    ("Own dynamics", ("own unemployment history",)),
    ("Age and participation", ("youth and prime-age unemployment", "participation and employment")),
    ("Skill composition", ("education composition", "unemployment by education")),
    ("Persistence", ("long-term unemployment share",)),
    ("Worker flows", ("labour-market flows",)),
    ("Regime flags", ("regime flags (break, COVID)",)),
    ("Country level and seasonality", (COUNTRY,)),
)


def renormalise(groups, shares) -> tuple:
    """Shares without country identity, rescaled so that every column adds to one."""
    groups = list(groups)
    if COUNTRY not in groups:
        raise ValueError(f"no {COUNTRY!r} row to remove")
    kept = [g for g in groups if g != COUNTRY]
    rest = np.asarray(shares, dtype=float)[[groups.index(g) for g in kept]]
    total = rest.sum(axis=0)
    if np.any(total <= 0):
        raise ValueError("a column holds no share outside country identity")
    return kept, rest / total


def channel_order(groups) -> list:
    """Row indices of `groups` in channel order."""
    groups = list(groups)
    return [groups.index(g) for _, members in CHANNELS + (DEMAND,) for g in members if g in groups]


def channel_totals(groups, shares) -> tuple:
    """Sum of the group shares of each channel present in `groups`."""
    groups, shares = list(groups), np.asarray(shares, dtype=float)
    present = [(name, [groups.index(g) for g in members if g in groups]) for name, members in CHANNELS + (DEMAND,)]
    present = [(name, rows) for name, rows in present if rows]
    return [name for name, _ in present], np.array([shares[rows].sum(axis=0) for _, rows in present])
