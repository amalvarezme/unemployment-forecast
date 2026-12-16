"""Sharp-interval invariants for Eq. 1-3, checked against independent enumeration."""

from itertools import combinations

import numpy as np
import pytest

from Unemployment_Forecast import bottleneck
from Unemployment_Forecast_Benchmark import fixtures

NAN = float("nan")
GERMANY = [[40621, 406, 1473], [392, 632, 327], [1082, 459, 17187]]


def vertex_oracle(visible, lower, upper, totals):
    """Enumerate the completion polytope cut at net zero and pairwise ties."""
    hidden = np.isnan(visible)
    fixed = np.where(hidden, 0, visible)
    basis = np.eye(9).reshape(9, 3, 3)[hidden.ravel()]
    dimension = len(basis)
    rows, mass = basis.sum(axis=2).T, basis.sum(axis=(1, 2))

    def net(table):
        return np.array([table[0, 1] - table[1, 0], table[1, 2] - table[2, 1],
                         table[2, 0] - table[0, 2]])

    base_net = net(fixed)
    gradients = np.array([net(cell) for cell in basis]).reshape(dimension, 3).T
    fixed_rows, fixed_total = fixed.sum(axis=1), fixed.sum()
    a = np.vstack((-np.eye(dimension), -rows, rows, -mass, mass))
    b = np.r_[np.zeros(dimension), fixed_rows - lower, upper - fixed_rows,
              fixed_total - totals[0], totals[1] - fixed_total]
    planes = np.vstack((a, gradients, gradients[[0, 0, 1]] - gradients[[1, 2, 2]]))
    rhs = np.r_[b, -base_net, base_net[[1, 2, 2]] - base_net[[0, 0, 1]]]
    values = []
    for indices in combinations(range(len(rhs)), dimension):
        ids = list(indices)
        try:
            x = np.linalg.solve(planes[ids], rhs[ids])
        except np.linalg.LinAlgError:
            continue
        if np.all(a @ x <= b + 1e-8):
            delta = base_net + gradients @ x
            numerator = min(delta) if min(delta) > 0 else min(0, max(delta))
            values.append(100 * numerator / (fixed_total + mass @ x))
    return (min(values), max(values), True) if values else (0, 0, False)


def test_sharp_within_outer_box():
    cases = fixtures.named() + fixtures.generated(9101, 40)[:40]
    feasible = [c for c in cases if bottleneck.interval(*fixtures.stack([c]))[2][0]]
    args = fixtures.stack(feasible)
    low, high, valid = bottleneck.interval(*args)
    outer_low, outer_high = bottleneck.outer_interval(*args)
    assert valid.all()
    assert np.all(outer_low <= low + 1e-9) and np.all(high <= outer_high + 1e-9)
    # The sharp interval is strictly tighter on the shared-mass fixture (3 edges, one budget).
    shared = fixtures.stack([fixtures.named()[0]])
    s_low, s_high, _ = bottleneck.interval(*shared)
    o_low, o_high = bottleneck.outer_interval(*shared)
    np.testing.assert_allclose([s_low[0], s_high[0]], [0, 100 / 3], atol=1e-12)
    both = bottleneck.interval(*fixtures.stack([fixtures.named()[4]]))
    np.testing.assert_allclose([both[0][0], both[1][0]], [-100 / 3, 100 / 3])
    assert o_high[0] == pytest.approx(100.0) and o_high[0] > s_high[0] + 1.0
    # Sharp means attained: it matches independent vertex enumeration, not just contained.
    for case in feasible[:25]:
        expected = vertex_oracle(case["visible"], case["lower"], case["upper"], case["totals"])
        got = bottleneck.interval(*fixtures.stack([case]))
        assert got[0][0] == pytest.approx(expected[0], abs=1e-9)
        assert got[1][0] == pytest.approx(expected[1], abs=1e-9)
    # Interior total: optimising each total endpoint separately is strictly inside.
    interior = fixtures.named()[1]
    _, hi, _ = bottleneck.interval(*fixtures.stack([interior]))
    for fixed_total in (13, 20):
        _, end_hi, _ = bottleneck.interval(interior["visible"][None], interior["lower"][None],
                                           interior["upper"][None], [[fixed_total] * 2])
        assert end_hi[0] < hi[0]
    np.testing.assert_allclose(hi, [25.0])
    # A true table inside the box has its circulation inside the interval.
    table = np.array(GERMANY, dtype=float)
    visible = table.copy()
    visible[[0, 0, 1, 2], [1, 2, 2, 0]] = NAN
    rows = table.sum(axis=1)
    lo, hi, ok = bottleneck.interval(visible[None], (rows - 150)[None], (rows + 200)[None],
                                     [[table.sum() - 120, table.sum() + 180]])
    assert ok[0] and lo[0] <= bottleneck.current(table[None])[0] <= hi[0]


def test_empty_box_refused():
    cases = fixtures.generated(9101, 20)
    feasible = [c for c in cases if c["name"].split("-")[1] == "feasible"]
    broken = [c for c in cases if c["name"].split("-")[1] == "incompatible"]
    assert bottleneck.interval(*fixtures.stack(feasible))[2].all()
    low, high, valid = bottleneck.interval(*fixtures.stack(broken))
    assert not valid.any()
    np.testing.assert_array_equal(low, 0)
    np.testing.assert_array_equal(high, 0)
    outer = bottleneck.outer_interval(*fixtures.stack(broken))
    np.testing.assert_array_equal(outer, 0)
    # Each named reason for emptiness is refused on its own.
    table = np.array([[0.1, 2.0, 0.0], [0.0, 0.2, 3.0], [4.0, 0.0, 0.3]])
    rows, mass = table.sum(axis=1), table.sum()
    tables = np.repeat(table[None], 5, axis=0)
    lower = np.stack([rows, rows + 1, rows, rows, rows])
    upper = np.stack([rows, rows + 2, rows, rows, rows])
    totals = [[mass, mass], [mass, mass + 15], [mass + 1, mass + 2], [0, mass], [mass, mass - 1]]
    low, high, valid = bottleneck.interval(tables, lower, upper, totals)
    assert valid.tolist() == [True, False, False, False, False]
    np.testing.assert_allclose(low, [200 / mass, 0, 0, 0, 0])
    np.testing.assert_allclose(high, [200 / mass, 0, 0, 0, 0])
    # The impossible fixture of the protocol is refused too, and a fully observed table is not.
    assert not bottleneck.interval(*fixtures.stack([fixtures.named()[5]]))[2][0]
    assert bottleneck.interval(*fixtures.stack([fixtures.named()[3]]))[2][0]
