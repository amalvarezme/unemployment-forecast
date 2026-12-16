"""Seeded synthetic fixtures named by the protocol (v04 E5). Harness material only."""

from __future__ import annotations

import hashlib
import json

import numpy as np

NAN = float("nan")
GENERATOR_SEEDS = (9101, 9102, 9103)
CASES_PER_SEED = 100


def _case(name, visible, lower, upper, totals):
    return dict(name=name, visible=np.array(visible, dtype=float), lower=np.array(lower, dtype=float),
                upper=np.array(upper, dtype=float), totals=np.array(totals, dtype=float))


def named():
    """The seven hand-built fixtures of E5, in their frozen order."""
    interior = [[0, NAN, 0], [0, 0, 4], [8, 0, 0]]
    order = [0, 2, 1]
    # Orientation reversal: relabel the states E, U, I as E, I, U.
    reverse = np.array(interior, dtype=float)[order][:, order]
    competing = np.zeros((3, 3))
    competing[[0, 1, 2], [1, 2, 0]] = NAN
    tied = [[0, NAN, 0], [0, 0, NAN], [3, 0, 0]]
    zero = np.array([[1., 2, 0], [2, 1, 0], [0, 0, 3]])
    rows = zero.sum(1)
    broken = np.array([[5., 1, 1], [1, 5, 1], [1, 1, 5]])
    return [
        _case("competing_edges", competing, [0] * 3, [9] * 3, [9, 9]),
        _case("interior_total", interior, [1, 4, 8], [8, 4, 8], [13, 20]),
        _case("interior_total_reversed", reverse, np.array([1, 4, 8])[order], np.array([8, 4, 8])[order], [13, 20]),
        _case("exact_zero", zero, rows, rows, [zero.sum(), zero.sum()]),
        _case("all_missing", np.full((3, 3), NAN), [0] * 3, [9] * 3, [9, 9]),
        # The row ceiling of the first row lies below an observed positive entry.
        _case("impossible_box", broken, [0] * 3, [4, 20, 20], [0.5, 60]),
        _case("tied_optimum", tied, [0, 0, 3], [3, 3, 3], [6, 9]),
    ]


def generated(seed, n=CASES_PER_SEED):
    """n feasible boxes, then n incompatible ones, from one generator seed."""
    rng = np.random.default_rng(seed)
    cases = []
    for kind in ("feasible", "incompatible"):
        for i in range(n):
            full = rng.integers(1, 9, size=(3, 3)).astype(float)
            visible = full.copy()
            visible.ravel()[rng.choice(9, 3, replace=False)] = NAN
            rows = full.sum(axis=1)
            lower, upper = rows - rng.integers(0, 7, 3), rows + rng.integers(0, 7, 3)
            totals = full.sum() + np.array([-5., 6.])
            if kind == "incompatible":
                observed = np.argwhere(np.isfinite(visible) & (visible > 0))
                row, col = observed[rng.integers(len(observed))]
                # Declare a row ceiling below an observed positive entry.
                upper[row] = visible[row, col] - 1
                lower[row] = min(lower[row], upper[row])
            cases.append(_case(f"seed{seed}-{kind}-{i:03d}", visible, lower, upper, totals))
    return cases


def e5_cases():
    """All E5 cases in their frozen order, with a checksum over their content."""
    cases = named()
    for seed in GENERATOR_SEEDS:
        cases += generated(seed)
    return cases, checksum(cases)


def checksum(cases):
    blob = [[c["name"], *(np.nan_to_num(c[k], nan=-1.).round(12).tolist()
                          for k in ("visible", "lower", "upper", "totals"))] for c in cases]
    return hashlib.sha256(json.dumps(blob, separators=(",", ":")).encode()).hexdigest()


def stack(cases):
    """Batch arrays (visible, lower, upper, totals) for a list of cases."""
    return tuple(np.stack([c[k] for c in cases]) for k in ("visible", "lower", "upper", "totals"))
