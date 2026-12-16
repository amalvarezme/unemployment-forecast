"""Cross-module structural checks of the r13 mathematical core (equations 1 to 7)."""

import numpy as np
import pytest
import torch

from sweep import SWEEP_SIZE, sweep
from Unemployment_Forecast import accounting, bottleneck, cayley, oracle, refinement
from Unemployment_Forecast_Benchmark import fixtures

torch.set_default_dtype(torch.float64)


def test_sharp_interval_matches_the_exact_oracle_on_the_named_fixtures():
    for case in fixtures.named():
        args = tuple(case[k][None] for k in ("visible", "lower", "upper", "totals"))
        low, high, feasible = (np.asarray(x)[0] for x in bottleneck.interval(*args))
        visible = [[None if np.isnan(v) else v for v in row] for row in case["visible"].tolist()]
        exact = oracle.solve(visible, case["lower"].tolist(), case["upper"].tolist(), case["totals"].tolist())
        assert bool(feasible) == exact["feasible"], case["name"]
        if exact["feasible"]:
            assert low == pytest.approx(float(exact["low"]), abs=1e-9), case["name"]
            assert high == pytest.approx(float(exact["high"]), abs=1e-9), case["name"]


def test_closed_form_response_range_equals_the_direct_solve_over_the_sweep():
    checked = 0
    for config in sweep(SWEEP_SIZE // 4):
        state, drive = config["state"], config["drivers"]
        n = state.shape[0]
        rng = torch.Generator().manual_seed(config["seed"])
        read = torch.randn(n, 2, generator=rng)
        decay = torch.rand(n, 2, generator=rng) + .1
        offset = torch.randn(n, generator=rng)
        gain = torch.rand(n, generator=rng) + .2
        lo = -torch.rand(n, generator=rng)
        hi = lo + torch.rand(n, generator=rng) + .1
        system = (state, drive, read, decay, offset, gain)
        low, high = cayley.envelope(lo, hi, *system)
        direct = refinement.direct_range(lo, hi, system)
        torch.testing.assert_close(direct[0], low, atol=1e-7, rtol=0)
        torch.testing.assert_close(direct[1], high, atol=1e-7, rtol=0)
        checked += n
    assert checked >= SWEEP_SIZE // 4


def test_accounting_projections_close_the_identity_on_random_triplets():
    rng = np.random.default_rng(0)
    raw = np.column_stack([rng.uniform(-10, 110, 300), rng.uniform(-10, 110, 300), rng.uniform(-10, 110, 300)])
    for projected in (accounting.reconcile(raw), accounting.close(raw, np.clip(raw[:, 2], 0, 100))):
        assert accounting.gap(projected).max() <= 1e-9
    assert accounting.violation_share(raw) > 0.9
