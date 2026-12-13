"""Numerical checks for the v03 raw distribution and mask contract."""
import math

import numpy as np
import pytest
import torch

from Unemployment_Forecast import evaluation, forecast, simulation, uncertainty as uq


@pytest.mark.parametrize('family', ['real', 'sim'])
def test_locked_hidden_features_and_coalitions(family):
    net = forecast.Shell('ph', 16) if family == 'real' else simulation.Student('main')
    x = torch.ones((3, 18 if family == 'real' else 30), dtype=torch.float64)
    keys = [('dev', i) for i in (1, 2, 3)]
    base = net.initial(x)
    before = torch.get_rng_state()
    with uq.locked(net, keys):
        encoded = net.initial(x)
        assert not torch.equal(encoded, base)
        pred = net.decode(encoded.repeat(16, 1))
        torch.testing.assert_close(pred, net.decode(encoded).repeat(16))
        assert torch.equal(net.initial(x), encoded)
        with pytest.raises(ValueError):
            net.initial(x[:2])
    assert torch.equal(before, torch.get_rng_state())
    assert torch.equal(net.initial(x), base)
    with uq.locked(net, keys[1:]):
        torch.testing.assert_close(net.initial(x[1:]), encoded[1:])
    with pytest.raises(RuntimeError):
        with uq.locked(net, keys):
            raise RuntimeError('abort trajectory')
    assert torch.equal(net.initial(x), base)


def test_total_variance_crps_and_quantiles():
    means = np.array([[1., 3.], [5., 7.]])
    sigmas = np.ones_like(means)*2.
    a = uq.mixture(means, sigmas, 1.)
    assert a['variance'] == dict(mask=1., member=4., observation=4.)
    assert a['spread'] == 3.
    expected = evaluation.score(1., list(means.flat), list(sigmas.flat), 1.)
    assert a['crps'] == pytest.approx(expected['crps'], abs=1e-12)
    for level, (lo, hi) in a['raw_intervals'].items():
        assert lo+hi == pytest.approx(8.)
        assert np.mean([math.erf((hi-m)/math.sqrt(8)) for m in means.flat]) == pytest.approx(int(level)/100)
    with pytest.raises(ValueError):
        uq.mixture(means, np.zeros_like(means), 2.)


def test_attribution_dispersion_and_interval_score():
    x = np.array([[[-1., 2.], [0., 2.]], [[0., 2.], [1., 2.]]])
    a = uq.attribution_summary(x)
    assert np.allclose(a['mask_var']+a['member_var'], np.var(x, axis=(0, 1)))
    assert a['zero'][0] == .5
    assert a['width'][1] == 0
    assert uq.interval_score(3., 0., 2., .8) == pytest.approx(12.)
    with pytest.raises(ValueError):
        uq.interval_score([1.], [0.], [math.inf], .95)
