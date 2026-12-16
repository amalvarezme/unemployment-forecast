"""The exact rational oracle against independent vertex enumeration (Eq. 1-3)."""

from fractions import Fraction

import numpy as np
import pytest

from test_bottleneck import vertex_oracle
from Unemployment_Forecast import bottleneck, oracle
from Unemployment_Forecast_Benchmark import fixtures

NAN = float("nan")


def exact(case):
    visible = [[None if np.isnan(v) else v for v in row] for row in case["visible"]]
    return oracle.solve(visible, case["lower"], case["upper"], case["totals"])


def test_oracle_matches_vertex_enumeration():
    rng = np.random.default_rng(1907)
    cases = []
    for _ in range(32):
        full = rng.integers(1, 9, size=(3, 3)).astype(float)
        visible = full.copy()
        visible.ravel()[rng.choice(9, 3, replace=False)] = NAN
        rows = full.sum(axis=1)
        cases.append(dict(visible=visible, lower=rows - rng.integers(0, 7, 3),
                          upper=rows + rng.integers(0, 7, 3), totals=full.sum() + np.array([-5., 6.])))
    cases += fixtures.named()[:5] + fixtures.named()[6:]
    for case in cases:
        result = exact(case)
        expected = vertex_oracle(case["visible"], case["lower"], case["upper"], case["totals"])
        assert result["feasible"] == expected[2]
        assert isinstance(result["low"], Fraction) and isinstance(result["high"], Fraction)
        assert float(result["low"]) == pytest.approx(expected[0], abs=1e-9)
        assert float(result["high"]) == pytest.approx(expected[1], abs=1e-9)
        if result["feasible"]:
            # The witnesses are original-scale feasible tables that attain the endpoints exactly.
            assert oracle.circulation(result["low_witness"]) == result["low"]
            assert oracle.circulation(result["high_witness"]) == result["high"]
    # The production solver agrees with the oracle, including the empty-set decision.
    pool = fixtures.named() + fixtures.generated(9102, 30)
    low, high, valid = bottleneck.interval(*fixtures.stack(pool))
    for i, case in enumerate(pool):
        result = exact(case)
        assert result["feasible"] == bool(valid[i])
        assert float(result["low"]) == pytest.approx(low[i], abs=1e-9)
        assert float(result["high"]) == pytest.approx(high[i], abs=1e-9)
    # Exact rational values on the interior-total fixture: 100/13 and 25.
    interior = exact(fixtures.named()[1])
    assert interior["low"] == Fraction(100, 13) and interior["high"] == Fraction(25)


def test_certificates_are_checked_exactly():
    # max x s.t. x + s = 3, x, s >= 0  -> x = 3, dual y = 1.
    a, b, c = [[Fraction(1), Fraction(1)]], [Fraction(3)], [Fraction(1), Fraction(0)]
    status, x, value, dual = oracle.simplex(c, a, b)
    assert (status, value, dual) == ("optimal", 3, [1])
    oracle._certify(c, a, b, x, value, dual)
    with pytest.raises(oracle.OracleError, match="dual infeasible"):
        oracle._certify(c, a, b, x, value, [Fraction(1, 2)])
    with pytest.raises(oracle.OracleError, match="duality gap"):
        oracle._certify(c, a, b, x, value + 1, dual)
    assert oracle.simplex(c, [[Fraction(1), Fraction(1)], [Fraction(1), Fraction(1)]],
                          [Fraction(3), Fraction(4)])[0] == "infeasible"
