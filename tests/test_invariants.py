"""r08 structural checks; numerical agreement is not a proof of stability."""

import math

import numpy as np
import pytest
import torch

from sweep import sweep, SWEEP_SIZE
from Unemployment_Forecast import attribution, dynamics, evaluation, forecast


def test_energy_and_discrete_balance():
    seen = set()
    for config in sweep():
        seen.add(config["seed"])
        torch.manual_seed(config["seed"])
        core = dynamics.PHCore()
        x = config["state"].requires_grad_()
        w = config["drivers"]
        gradient, = torch.autograd.grad(core.H(x).sum(), x)
        torch.testing.assert_close(core.gradH(x), gradient, atol=1e-12, rtol=1e-12)
        J, R, _ = core.mats(x)
        assert torch.linalg.eigvalsh(core.M()).min() >= core.m0 - 1e-12
        assert torch.linalg.eigvalsh(R).min() >= core.eps - 1e-12
        torch.testing.assert_close(J, -J.transpose(1, 2))
        with torch.no_grad():
            xp, aux = core.substep(x, w, config["dt"], collect=True)
            assert aux["res_norm"].max() <= core.tol
            assert aux["balance_err"].abs().max() <= 1e-8
            assert (aux["diss"] >= 0).all()
            delta = (aux["gbar"] * (xp-x)).sum(1)
            torch.testing.assert_close(delta, core.H(xp)-core.H(x), rtol=0, atol=1e-12)
            g, fallback = core.dgrad(x, x)
            assert fallback.all()
            torch.testing.assert_close(g, gradient)
    assert len(seen) == SWEEP_SIZE


def test_matched_additive_control():
    widths, counts = forecast.matched_widths()
    assert widths == {"ph": 16, "a": 13, "b": 57}
    assert all(abs(c/counts["ph"]-1) <= .05 for c in counts.values())
    field = dynamics.StableField(widths["b"])
    for layer in field.f_layers:
        assert torch.linalg.matrix_norm(layer.weight_sn(), 2) <= 1 + 1e-12
    x, w = torch.randn(2, 3, 2, dtype=torch.float64)
    zero = torch.zeros_like(w)
    for state in [x, x+2.]:
        rate, _ = field.rate(state, state, w)
        torch.testing.assert_close(rate - field.f(state) + 1.5*state, w @ field.G.T)


def test_solver_rejects_unresolved_and_nonfinite(monkeypatch):
    net = forecast.Shell("a", 13)
    x = torch.ones((1, 2), dtype=torch.float64)
    monkeypatch.setattr(net.core, "max_iter", 1)
    with pytest.raises(ArithmeticError, match="unresolved"):
        net.month(x, x)
    assert net.stats["retries"] == 3
    with pytest.raises(ArithmeticError, match="nonfinite"):
        net.month(x, x * float("inf"))


def test_two_driver_efficiency():
    cpi, fx = attribution.shapley(4., 7., 6., 11.)
    assert cpi == 4. and fx == 3.
    assert attribution.agreement([(1., 1.), (2., -1.), (0., 1.)]) == {
        "n": 3, "agreement": 1, "flips": 1, "agreement_rate": 1/3, "flip_rate": 1/3}
    assert attribution.agreement([])["flip_rate"] is None


def test_mixture_score_and_undefined_scale():
    single = evaluation.score(2., [2.], [1.], None)
    assert single["mase"] is None
    assert single["crps"] == pytest.approx((math.sqrt(2)-1)/math.sqrt(math.pi))
    result = evaluation.score(3., [1., 3.], [.01, .01], 2.)
    assert result["mae"] == 1. and result["mase"] == .5
    assert result["spread"] == pytest.approx(math.sqrt(1.0001))
    assert result["crps"] == pytest.approx(.5 + .005*(math.sqrt(2)-1)/math.sqrt(math.pi))
    with pytest.raises(ValueError):
        evaluation.score(1., [1.], [0.], 0.)


def test_delayed_resolution_and_support():
    dates = [f"{2000+i//12}-{1+i%12:02}" for i in range(50)]
    rows = evaluation.intervals(dates, [1.]*50, [0.]*50, [1.]*50, 6, .8)
    assert rows[24]["status"] == "not_estimable" and rows[24]["support"] == 19
    assert rows[25]["support"] == 20 and rows[25]["upper"] == 1.
    assert rows[-1]["support"] == 24
    losses = np.random.default_rng(0).random((50, 3, 3))
    assert evaluation.paired_inference(dates[:2], losses[:2])["status"] == "not_estimable"
    assert evaluation.paired_inference(dates[1:15]+dates[16:], np.delete(losses[1:], 14, 0))["status"] == "not_estimable"
    assert evaluation.paired_inference(dates, losses)["status"] == "descriptive_only"
