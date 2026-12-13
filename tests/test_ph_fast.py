"""Regression for the two-dimensional pH solver's work per fixed-point step."""
from unittest.mock import patch

import pytest
import torch

from Unemployment_Forecast.dynamics import PHCore


@pytest.mark.parametrize('n', [1, 64])
def test_energy_and_gradient_match_reference(n):
    torch.manual_seed(10)
    core = PHCore()
    x = torch.randn(n, 2, dtype=torch.float64, requires_grad=True)
    expected = .5*torch.einsum("bi,ij,bj->b", x, core.M(), x)+core.psi(x)
    actual = core.H(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    params = (x, core.B, core.psi_W1, core.psi_w2)
    a = torch.autograd.grad(actual.sum(), params)
    b = torch.autograd.grad(expected.sum(), params)
    for lhs, rhs in zip(a,b):
        torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)


def test_no_grad_fixed_point_hoists_constant_terms():
    torch.manual_seed(11)
    core = PHCore()
    x, w = torch.randn(2,64,2, dtype=torch.float64)
    with patch.object(core, 'M', wraps=core.M) as matrix:
        y, _ = core.substep(x,w,.5)
    assert torch.isfinite(y).all()
    # One solve matrix followed by the original differentiable updates.
    assert matrix.call_count == 1 + 3 * core.n_grad
    with torch.no_grad():
        core.B.add_(.1)
    z, _ = core.substep(x,w,.5)
    assert not torch.equal(y,z)
