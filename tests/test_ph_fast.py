"""Regression for accuracy and work per two-dimensional pH fixed-point step."""
from decimal import Decimal, localcontext
from unittest.mock import patch

import pytest
import torch

from Unemployment_Forecast.dynamics import PHCore


def test_small_step_discrete_gradient_matches_high_precision_secant():
    # An axis-aligned increment fixes the first component of the discrete
    # gradient exactly by the energy secant. Use the actual float endpoints.
    core = PHCore(psi_hid=1, nu=0.5, m0=0.5)
    with torch.no_grad():
        core.B.copy_(torch.eye(2))
        core.psi_W1.copy_(torch.tensor([[1., -1.]]))
        core.psi_w2.fill_(2.)
        core.psi_b2.fill_(0.25)
    x = torch.tensor([[8., 8.], [8., 8.]], dtype=torch.float64)
    xp = x.clone()
    xp[:, 0] += x.new_tensor([1.78e-6, -3.68e-6])
    gradient, fallback = core.dgrad(x, xp)
    assert not fallback.any()

    def energy(a):
        e = (2 * (a - 8)).exp()
        logit = 2 * (e - 1) / (e + 1) + Decimal('0.25')
        return Decimal('0.75') * (a*a + 64) + (1 + logit.exp()).ln() / 2

    with localcontext() as ctx:
        ctx.prec = 90
        start = Decimal(8)
        ends = map(Decimal.from_float, xp[:, 0].tolist())
        reference = [float((energy(a) - energy(start)) / (a - start)) for a in ends]
    torch.testing.assert_close(gradient[:, 0], x.new_tensor(reference), rtol=0, atol=1e-13)


def test_discrete_gradient_preserves_balance_and_derivatives():
    torch.manual_seed(23)
    core = PHCore()
    x = torch.randn(3, 2, dtype=torch.float64, requires_grad=True)
    xp = torch.randn_like(x, requires_grad=True)
    g, fb = core.dgrad(x, xp)
    assert not fb.any()
    # Older callers supply the per-row energy rather than the hidden state.
    cached, _ = core.dgrad(x, xp, fixed=(core.M(), core.H(x)))
    torch.testing.assert_close(cached, g, rtol=0, atol=0)
    delta = (g * (xp - x)).sum(-1)
    exact = core.H(xp) - core.H(x)
    torch.testing.assert_close(delta, exact, rtol=0, atol=1e-14)
    params = (x, xp, core.B, core.psi_W1, core.psi_w2, core.psi_b2)
    for a, b in zip(torch.autograd.grad(delta.sum(), params),
                    torch.autograd.grad(exact.sum(), params), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-13)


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
    assert matrix.call_count == 1 + core.n_grad
    with torch.no_grad():
        core.B.add_(.1)
    z, _ = core.substep(x,w,.5)
    assert not torch.equal(y,z)


def test_discrete_gradient_crosses_softplus_linear_threshold():
    core = PHCore(psi_hid=1, nu=0.5, m0=0.5)
    with torch.no_grad():
        core.B.copy_(torch.eye(2))
        core.psi_W1.copy_(torch.tensor([[1., 0.]]))
        core.psi_w2.fill_(2.5)
        core.psi_b2.fill_(20.)
    x = torch.tensor([[-1e-6, 0.], [1e-6, 0.]], dtype=torch.float64)
    xp = x.flip(0)
    g, fallback = core.dgrad(x, xp)
    assert not fallback.any()
    # The piecewise softplus differs by about 2e-9 at the threshold.
    # Omitting this jump causes a discrete gradient error of about 5e-4.
    with localcontext() as ctx:
        ctx.prec = 60
        a = Decimal.from_float(x[1, 0].item())
        e = (2*a).exp()
        dt = Decimal('2.5')*(e-1)/(e+1)
        lower = (1+(20-dt).exp()).ln()
        upper = 20+dt
        secant = float((upper-lower)/(4*a))
    torch.testing.assert_close(g[:, 0], x.new_full((2,), secant), rtol=0, atol=2e-9)
