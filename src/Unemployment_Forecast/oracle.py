"""Exact rational oracle for the sharp circulation interval of Eq. 1-3.

This is new code, independent of `bottleneck.py`: no vertex formulas, no
envelope reduction and no floating point inside the solver. The completion set
of Eq. 1 is split into closed regions by the sign of each net edge of Eq. 2
(and, where a minimum or maximum edge matters, by which edge attains it). On
each region the ratio objective is a linear fractional program, which the
Charnes-Cooper scaling `y = F / T(F)`, `s = 1 / T(F)` turns into an ordinary
linear program. Each program is solved over `fractions.Fraction` by a
two-phase simplex with Bland's rule, and every optimum is certified: the
original-scale witness `F = y / s` is checked against the box and the primal
and dual objectives are required to coincide exactly.

Only `numpy`-free Python is used by the solver; floats are accepted as the
exact binary rationals they denote.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import product

__provenance__ = {
    "revision": "research-concept-hamiltonian-informed-neural-forecasting-of-unemployment-r13.md",
    "sections": ["Model"],
    "equations": ["1", "2", "3"],
    "invariants": ["oracle_matches_vertex_enumeration"],
}

EDGES = ((0, 1), (1, 2), (2, 0))  # E->U, U->I, I->E; each net edge is F[i,j] - F[j,i]
N_CELLS = 9
_ZERO, _ONE = Fraction(0), Fraction(1)


class OracleError(ArithmeticError):
    """The certificate failed: an unresolved solve, never a silent number."""


def _solve_linear(matrix, rhs):
    """Solve a square rational system by Gauss-Jordan elimination."""
    n = len(matrix)
    work = [list(row) + [value] for row, value in zip(matrix, rhs)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if work[r][col] != 0), None)
        if pivot is None:
            raise OracleError("singular basis")
        work[col], work[pivot] = work[pivot], work[col]
        scale = work[col][col]
        work[col] = [v / scale for v in work[col]]
        for r in range(n):
            if r != col and work[r][col] != 0:
                factor = work[r][col]
                work[r] = [a - factor * b for a, b in zip(work[r], work[col])]
    return [work[r][n] for r in range(n)]


def simplex(c, a, b):
    """Maximise c.x subject to a.x = b, x >= 0 over the rationals.

    Returns (status, x, objective, dual); status is 'optimal' or 'infeasible'
    (a program that is unbounded cannot be built here and raises OracleError).
    """
    m, n = len(a), len(c)
    rows = []
    for row, value in zip(a, b):
        sign = -1 if value < 0 else 1
        rows.append(([sign * v for v in row], sign * value, sign))
    # Phase 1: one artificial variable per row.
    table = [r[0] + [_ONE if i == j else _ZERO for j in range(m)] + [r[1]] for i, r in enumerate(rows)]
    basis = [n + i for i in range(m)]
    width = n + m

    def reduced_costs(cost):
        z = list(cost) + [_ZERO]
        for i, col in enumerate(basis):
            if cost[col] != 0:
                z = [zj - cost[col] * tj for zj, tj in zip(z, table[i])]
        return z

    def pivot(row, col, z=None):
        scale = table[row][col]
        table[row] = [v / scale for v in table[row]]
        pivot_row = table[row]
        for r in range(len(table)):
            if r != row and table[r][col] != 0:
                factor = table[r][col]
                table[r] = [x - factor * y for x, y in zip(table[r], pivot_row)]
        if z is not None and z[col] != 0:
            factor = z[col]
            z[:] = [x - factor * y for x, y in zip(z, pivot_row)]
        basis[row] = col

    def optimise(cost, allowed):
        z = reduced_costs(cost)
        while True:
            entering = next((j for j in allowed if z[j] > 0), None)  # Bland: lowest index
            if entering is None:
                return
            ratios = [(table[i][-1] / table[i][entering], basis[i], i)
                      for i in range(len(table)) if table[i][entering] > 0]
            if not ratios:
                raise OracleError("unbounded program")
            pivot(min(ratios)[2], entering, z)

    optimise([_ZERO] * n + [Fraction(-1)] * m, range(width))
    if sum(table[i][-1] for i in range(len(table)) if basis[i] >= n) > 0:
        return "infeasible", None, None, None
    # Drive zero-level artificials out of the basis, dropping redundant rows.
    for i in range(len(table) - 1, -1, -1):
        if basis[i] >= n:
            col = next((j for j in range(n) if table[i][j] != 0), None)
            if col is None:
                del table[i], basis[i]
                rows[i] = None
            else:
                pivot(i, col)
    optimise(list(c) + [_ZERO] * m, range(n))
    x = [_ZERO] * n
    for i, col in enumerate(basis):
        x[col] = table[i][-1]
    objective = sum(ci * xi for ci, xi in zip(c, x))
    # Dual vector from B^T y = c_B on the kept rows; dropped rows get zero.
    kept = [i for i, r in enumerate(rows) if r is not None]
    basis_matrix = [[rows[i][0][col] for i in kept] for col in basis]
    y_kept = _solve_linear(basis_matrix, [c[col] for col in basis])
    dual = [_ZERO] * m
    for k, i in enumerate(kept):
        dual[i] = y_kept[k] * rows[i][2]
    return "optimal", x, objective, dual


def _certify(c, a, b, x, objective, dual):
    """Primal feasibility, dual feasibility and equal objectives, all exactly."""
    for row, value in zip(a, b):
        if sum(r * v for r, v in zip(row, x)) != value:
            raise OracleError("primal infeasible witness")
    if any(v < 0 for v in x):
        raise OracleError("negative variable")
    for j in range(len(c)):
        if sum(dual[i] * a[i][j] for i in range(len(a))) < c[j]:
            raise OracleError("dual infeasible")
    if sum(d * v for d, v in zip(dual, b)) != objective:
        raise OracleError("duality gap")


# Variables of every region program: y (nine scaled cells), s = 1 / T(F), t.
S, T, NVARS = 9, 10, 11


def _vec(**entries):
    row = [_ZERO] * NVARS
    for key, value in entries.items():
        row[int(key[1:])] = value
    return row


def _net(i):
    """Coefficient vector of the scaled net edge i over the program variables."""
    a, b = EDGES[i]
    row = [_ZERO] * NVARS
    row[3 * a + b], row[3 * b + a] = _ONE, -_ONE
    return row


def _neg(row):
    return [-v for v in row]


def _add(*rows):
    return [sum(values, _ZERO) for values in zip(*rows)]


def _common(visible, lower, upper, totals):
    """Rows shared by every region: the box of Eq. 1 after Charnes-Cooper scaling."""
    rows = [([_ONE] * 9 + [_ZERO, _ZERO], "=", _ONE)]
    for i in range(3):
        for j in range(3):
            if visible[i][j] is not None:
                row = _vec()
                row[3 * i + j], row[S] = _ONE, -visible[i][j]
                rows.append((row, "=", _ZERO))
    for i in range(3):
        row = _vec()
        for j in range(3):
            row[3 * i + j] = _ONE
        up, down = list(row), _neg(row)
        up[S], down[S] = -upper[i], lower[i]
        rows += [(up, "<=", _ZERO), (down, "<=", _ZERO)]
    # T- <= T <= T+ becomes T- s <= 1 and 1 <= T+ s.
    rows += [(_vec(s9=totals[0]), "<=", _ONE), (_vec(s9=-totals[1]), "<=", -_ONE)]
    return rows


def _solve_region(rows, objective):
    """Assemble standard form with slacks, solve, certify; None when empty."""
    slacks = sum(1 for _, sense, _ in rows if sense == "<=")
    n = NVARS + slacks
    a, b, k = [], [], 0
    for coeffs, sense, rhs in rows:
        row = list(coeffs) + [_ZERO] * slacks
        if sense == "<=":
            row[NVARS + k] = _ONE
            k += 1
        a.append(row)
        b.append(rhs)
    c = list(objective) + [_ZERO] * slacks
    status, x, value, dual = simplex(c, a, b)
    if status != "optimal":
        return None
    _certify(c, a, b, x, value, dual)
    if x[S] <= 0:
        raise OracleError("zero scale")
    witness = [[x[3 * i + j] / x[S] for j in range(3)] for i in range(3)]
    return value, witness


def _sign_rows(pattern):
    """Closed region where each net edge i has the sign pattern[i] (or zero)."""
    return [(_neg([p * v for v in _net(i)]), "<=", _ZERO) for i, p in enumerate(pattern)]


def circulation(table):
    """Exact k(F) of Eq. 2 in percentage points for one complete rational table."""
    nets = [table[a][b] - table[b][a] for a, b in EDGES]
    total = sum(sum(r) for r in table)
    return 100 * (max(0, min(nets)) + min(0, max(nets))) / total


def _check_box(witness, visible, lower, upper, totals):
    total = sum(sum(r) for r in witness)
    ok = totals[0] <= total <= totals[1] and all(v >= 0 for r in witness for v in r)
    for i in range(3):
        ok &= lower[i] <= sum(witness[i]) <= upper[i]
        for j in range(3):
            if visible[i][j] is not None:
                ok &= witness[i][j] == visible[i][j]
    if not ok:
        raise OracleError("witness outside the box")


def solve(visible, lower, upper, totals):
    """Exact interval of one box.

    `visible` is a 3x3 nested list with None for hidden cells; `lower` and
    `upper` are the three row limits and `totals` is (T-, T+). Values may be
    ints, floats or Fractions. Returns a dict with `feasible`, the exact `low`
    and `high` (percentage points), the original-scale witnesses that attain
    them, and the number of programs solved and certified.
    """
    visible = [[None if v is None else Fraction(v) for v in row] for row in visible]
    lower, upper = [Fraction(v) for v in lower], [Fraction(v) for v in upper]
    totals = [Fraction(v) for v in totals]
    result = dict(feasible=False, low=_ZERO, high=_ZERO, low_witness=None, high_witness=None,
                  programs=0, certified=0)
    if totals[0] <= 0 or totals[0] > totals[1]:
        return result
    common = _common(visible, lower, upper, totals)
    found = []  # (value in percentage points, witness)
    programs = 0

    def run(region, objective, scale):
        nonlocal programs
        programs += 1
        solved = _solve_region(common + region, objective)
        if solved is not None:
            found.append((100 * scale * solved[0], solved[1]))

    # An empty box is decided once, before any region is split off.
    programs += 1
    if _solve_region(common, _vec()) is None:
        result["programs"] = programs
        return result
    nets = [_net(i) for i in range(3)]
    t_row = _vec(t10=_ONE)
    for pattern in product((1, -1), repeat=3):
        region = _sign_rows(pattern)
        if pattern == (1, 1, 1):
            # k = min_i n_i. Highest: maximise t subject to n_i >= t.
            run(region + [(_add(t_row, _neg(n)), "<=", _ZERO) for n in nets], t_row, 1)
            # Lowest: the edge j attaining the minimum, minimised.
            for j in range(3):
                bound = [(_add(nets[j], _neg(nets[i])), "<=", _ZERO) for i in range(3) if i != j]
                run(region + bound, _neg(nets[j]), -1)
        elif pattern == (-1, -1, -1):
            # k = max_i n_i <= 0. Highest: the edge j attaining the maximum.
            for j in range(3):
                bound = [(_add(nets[i], _neg(nets[j])), "<=", _ZERO) for i in range(3) if i != j]
                run(region + bound, nets[j], 1)
            # Lowest: maximise t subject to n_i <= -t.
            run(region + [(_add(n, t_row), "<=", _ZERO) for n in nets], t_row, -1)
        else:
            # Mixed signs: k = 0 wherever the region is nonempty.
            run(region, _vec(), 0)
    result["programs"] = programs
    if not found:
        return result
    low, high = min(found, key=lambda r: r[0]), max(found, key=lambda r: r[0])
    for value, witness in (low, high):
        _check_box(witness, visible, lower, upper, totals)
        if circulation(witness) != value:
            raise OracleError("witness does not attain its value")
    return dict(result, feasible=True, low=low[0], high=high[0], low_witness=low[1],
                high_witness=high[1], certified=len(found))
