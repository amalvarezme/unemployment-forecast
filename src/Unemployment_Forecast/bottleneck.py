"""Sharp signed circulation intervals for partially released 3x3 tables.

Ported from `datasets/ia-hln-v4/bottleneck.py` (equations 1-3) and the edgewise
support routine of `datasets/ia-hln-v3/intervals.py`, which supplies the
independent outer box and the v3 comparator's linear support.

Visible EUI tables are nonnegative real masses with NaN only for hidden cells;
row bounds and a positive total range bound the completion set (Eq. 1). The
signed bottleneck of Eq. 2 is returned in percentage points of the linked
population, and `interval` reduces Eq. 3 to the seven subsets of the three
directed edges. No integer counts and no column margins are assumed.
"""

from itertools import combinations

import numpy as np
import torch
from torch import Tensor

__provenance__ = {
    "revision": "research-concept-hamiltonian-informed-neural-forecasting-of-unemployment-r13.md",
    "sections": ["Model"],
    "equations": ["1", "2", "3"],
    "invariants": ["sharp_within_outer_box", "empty_box_refused"],
}

# Nonempty subsets of EU-UE, UI-IU, IE-EI, with singleton subsets first.
_SUBSETS = np.array([[bool(mask & 1 << bit) for bit in range(3)]
                     for mask in (1, 2, 4, 3, 5, 6, 7)])
_SIZE = _SUBSETS.sum(axis=1)
_SLOPE = np.array([1, 0, -1]) / _SIZE[:, None]
_DISTINCT_SLOPES = np.unique(_SLOPE)
_SLOPE_GROUPS = tuple(_SLOPE == slope for slope in _DISTINCT_SLOPES)
_WEIGHTS = np.zeros((7, 3, 3))
_FORWARD, _NEXT = [0, 1, 2], [1, 2, 0]
_WEIGHTS[:, _FORWARD, _NEXT] = _SUBSETS
_WEIGHTS[:, _NEXT, _FORWARD] = -_WEIGHTS[:, _FORWARD, _NEXT]


def current(full: np.ndarray) -> np.ndarray:
    """Signed E→U→I→E circulation as a percentage of each complete table's mass."""
    full = np.asarray(full, dtype=float)
    net = full[:, _FORWARD, _NEXT] - full[:, _NEXT, _FORWARD]
    signed = np.maximum(0, net.min(axis=1)) + np.minimum(0, net.max(axis=1))
    mass = full.sum(axis=(1, 2))
    return np.divide(signed, mass, out=np.zeros_like(signed), where=mass > 0) * 100


def _within_roundoff(left, right):
    # Match the v3 release's scale-relative allowance for short sums.
    scale = np.maximum(np.abs(left), np.abs(right))
    return left - right <= (8 * np.finfo(float).eps) * scale


def _max_envelope(intercepts, slopes, base_mass, lower, upper):
    """Maximize the lower envelope of (intercept+slope*x)/(base_mass+x)."""
    def envelope(x):
        return (intercepts + x[:, None] * slopes).min(axis=1) / (base_mass + x)

    best = np.maximum(envelope(lower), envelope(upper))
    for i, j in combinations(range(len(slopes)), 2):
        cross = (intercepts[:, i] - intercepts[:, j]) / (slopes[j] - slopes[i])
        best = np.maximum(best, envelope(np.clip(cross, lower, upper)))
    return best


def _signed_upper(weights, hidden, fixed, mandatory, capacity, mass, lower, upper):
    # For each subset, every missing unit in a row gets that row's best coefficient.
    masked = np.where(hidden[:, None], weights, -np.inf)
    coefficients = np.where(hidden.any(axis=2)[:, None], masked.max(axis=3), 0)
    baseline = ((fixed[:, None] * weights).sum(axis=(2, 3))
                + (coefficients * mandatory[:, None]).sum(axis=2))
    positive = np.where(coefficients > 0, capacity[:, None], 0).sum(axis=2)
    neutral = np.where(coefficients == 0, capacity[:, None], 0).sum(axis=2)
    # The three linear branches have slopes +1, 0, -1 before subset averaging.
    intercepts = np.stack((baseline, baseline + positive,
                           baseline + 2 * positive + neutral), axis=-1) / _SIZE[:, None]

    # In a lower envelope, branches with the same slope retain only the lowest intercept.
    compact = np.stack([intercepts[:, group].min(axis=1) for group in _SLOPE_GROUPS], axis=1)
    bottleneck = _max_envelope(compact, _DISTINCT_SLOPES, mass, lower, upper)
    single = np.maximum.reduce([
        _max_envelope(intercepts[:, idx], _SLOPE[idx], mass, lower, upper)
        for idx in range(3)
    ])
    return np.maximum(0, bottleneck) + np.minimum(0, single)


def diagnose(visible, lower, upper, totals) -> dict:
    """Which condition of Eq. 1's box fails, per release: the reason codes of an incompatible case.

    The same conditions `interval` checks, named; a release is feasible exactly
    when none of them holds.
    """
    visible, lower, upper, totals = (np.asarray(x, dtype=float) for x in (visible, lower, upper, totals))
    hidden = np.isnan(visible)
    fixed_rows = np.where(hidden, 0, visible).sum(axis=2)
    open_rows = hidden.any(axis=2)
    row_min = np.where(open_rows, np.maximum(fixed_rows, lower), fixed_rows)
    row_max = np.where(open_rows, upper, fixed_rows)
    total_lower, total_upper = totals.T
    return {
        "reversed_row_bounds": ~(lower <= upper).all(axis=1),
        "row_floor_above_ceiling": ~_within_roundoff(row_min, upper).all(axis=1),
        "row_ceiling_below_floor": ~_within_roundoff(lower, row_max).all(axis=1),
        "nonpositive_total": ~(total_lower > 0),
        "reversed_total": ~(total_lower <= total_upper),
        "mass_above_total": ~_within_roundoff(row_min.sum(axis=1), total_upper),
        "total_above_capacity": ~_within_roundoff(total_lower, row_max.sum(axis=1)),
    }


def interval(visible: np.ndarray, lower: np.ndarray, upper: np.ndarray,
             totals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (sharp lower, sharp upper, feasible) vectors, each shaped [n].

    Visible EUI tables [n,3,3] are nonnegative real masses, with NaN only for
    hidden cells. Lower/upper [n,3] are finite absolute row bounds, and totals
    [n,2] contains the finite absolute total bounds with a positive lower bound.
    Bounds are in percentage points. Incompatible releases yield (0, 0, False).
    Missing cells are nonnegative; no column margins are imposed.
    """
    visible, lower, upper, totals = (np.asarray(x, dtype=float)
                                     for x in (visible, lower, upper, totals))
    hidden = np.isnan(visible)
    fixed = np.where(hidden, 0, visible)
    fixed_rows = fixed.sum(axis=2)
    open_rows = hidden.any(axis=2)
    row_min = np.where(open_rows, np.maximum(fixed_rows, lower), fixed_rows)
    row_max = np.where(open_rows, upper, fixed_rows)
    mass, max_mass = row_min.sum(axis=1), row_max.sum(axis=1)
    total_lower, total_upper = totals.T
    feasible = (
        (lower <= upper).all(axis=1)
        & _within_roundoff(row_min, upper).all(axis=1)
        & _within_roundoff(lower, row_max).all(axis=1)
        & (total_lower > 0)
        & (total_lower <= total_upper)
        & _within_roundoff(mass, total_upper)
        & _within_roundoff(total_lower, max_mass)
    )

    lo, hi = np.zeros_like(mass), np.zeros_like(mass)
    if not feasible.any():
        return lo, hi, feasible
    mandatory = (row_min - fixed_rows)[feasible]
    capacity = np.maximum(0, (row_max - row_min)[feasible])
    available = capacity.sum(axis=1)
    base = mass[feasible]
    need = np.clip(total_lower[feasible] - base, 0, available)
    allow = np.clip(total_upper[feasible] - base, 0, available)
    args = hidden[feasible], fixed[feasible], mandatory, capacity, base, need, allow
    hi[feasible] = 100 * _signed_upper(_WEIGHTS, *args)
    lo[feasible] = -100 * _signed_upper(-_WEIGHTS, *args)
    return lo, hi, feasible



def _within_roundoff_torch(left: Tensor, right: Tensor) -> Tensor:
    """Compare quantities assembled by up to two three-term reductions."""
    scale = torch.maximum(left.abs(), right.abs())
    return (left - right) <= (8 * torch.finfo(left.dtype).eps) * scale


def _max_optional(
    coefficient: Tensor, capacity: Tensor, required: Tensor, allowed: Tensor
) -> Tensor:
    profitable = torch.where(coefficient > 0, capacity, 0).sum(dim=1)
    amount = torch.minimum(torch.maximum(profitable, required), allowed)
    values, order = coefficient.sort(dim=1, descending=True, stable=True)
    slots = capacity.gather(1, order)
    preceding = torch.cat((torch.zeros_like(slots[:, :1]), slots[:, :-1].cumsum(1)), dim=1)
    fill = torch.minimum((amount[:, None] - preceding).clamp_min(0), slots)
    return (values * fill).sum(dim=1)


def edge_support(
    w: Tensor, visible: Tensor, lower: Tensor, upper: Tensor, totals: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Return sharp minimum, maximum and feasibility vectors, each shaped [N].

    Inputs are CPU float64: weights and visible EUI cells [N, 3, 3],
    absolute row-total bounds [N, 3] each, and absolute table-total bounds
    [N, 2] in lower/upper order. Only visible cells may be NaN (hidden).
    Missing cells are nonnegative; no column constraints are imposed.
    Weights and bounds are finite. Infeasible samples return zero bounds
    with zero weight gradients; always check the feasibility vector.
    """
    hidden = visible.isnan()
    fixed = torch.where(hidden, 0, visible)
    fixed_rows = fixed.sum(dim=2)
    open_rows = hidden.any(dim=2)

    row_min = torch.where(open_rows, torch.maximum(fixed_rows, lower), fixed_rows)
    row_max = torch.where(open_rows, upper, fixed_rows)
    total_min = row_min.sum(dim=1)
    total_max = row_max.sum(dim=1)
    total_lower, total_upper = totals.unbind(dim=1)

    feasible = (
        (lower <= upper).all(dim=1)
        & _within_roundoff_torch(row_min, upper).all(dim=1)
        & _within_roundoff_torch(lower, row_max).all(dim=1)
        & (total_lower <= total_upper)
        & _within_roundoff_torch(total_min, total_upper)
        & _within_roundoff_torch(total_lower, total_max)
    )

    mandatory = (row_min - fixed_rows).clamp_min(0)
    capacity = (row_max - row_min).clamp_min(0)
    available = capacity.sum(dim=1)
    required = torch.minimum((total_lower - total_min).clamp_min(0), available)
    allowed = torch.minimum((total_upper - total_min).clamp_min(0), available)
    observed = (w * fixed).sum(dim=(1, 2))

    def maximum(weights: Tensor) -> Tensor:
        best_hidden = weights.masked_fill(~hidden, -torch.inf).amax(dim=2)
        coefficient = torch.where(open_rows, best_hidden, 0)
        baseline = (coefficient * mandatory).sum(dim=1)
        return baseline + _max_optional(coefficient, capacity, required, allowed)

    lo = observed - maximum(-w)
    hi = observed + maximum(w)
    return torch.where(feasible, lo, 0), torch.where(feasible, hi, 0), feasible


def outer_interval(visible, lower, upper, totals):
    """Loose independent box: optimise each net edge alone, divide by the total bounds.

    This is the edgewise shortcut of the protocol (E5): every edge may use the
    whole budget, so the box contains the sharp interval and is generally
    wider. Returns (low, high) in percentage points, shape [n]; infeasible
    releases give (0, 0).
    """
    visible = np.asarray(visible, dtype=float)
    low, high, feasible = [], [], None
    for i in range(3):
        weight = np.zeros_like(visible)
        weight[:, i, (i + 1) % 3] = 1
        weight[:, (i + 1) % 3, i] = -1
        a, b, feasible = edge_support(*(torch.as_tensor(np.asarray(x, dtype=float))
                                        for x in (weight, visible, lower, upper, totals)))
        low.append(a.numpy())
        high.append(b.numpy())
    totals = np.asarray(totals, dtype=float)

    def ratio(net, bound):
        k = np.maximum(0, np.min(net, 0)) + np.minimum(0, np.max(net, 0))
        return 100 * k / bound

    # The smallest total makes a positive numerator largest and a negative one most negative.
    top = np.maximum(ratio(high, totals[:, 0]), ratio(high, totals[:, 1]))
    bottom = np.minimum(ratio(low, totals[:, 0]), ratio(low, totals[:, 1]))
    feasible = feasible.numpy()
    return np.where(feasible, bottom, 0.), np.where(feasible, top, 0.)
