"""H5: a strict structural sign survives nested refinement and re-encoding (Eq. 6)."""

import numpy as np
import pytest
import torch as t

from fixtures import write_source
from Unemployment_Forecast import cayley, joint, refinement, releases

t.set_default_dtype(t.float64)
t.set_num_threads(1)


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    path = tmp_path_factory.mktemp("refinement") / "cells.csv.gz"
    write_source(path)
    clean, partial = releases.load(path)
    parts = releases.windows(clean, partial)
    band = np.array([20.0, 10.0, 0.03])  # tight pre-2015 tolerances: strict cycles exist on the toy panel
    keys = parts["test"][::9][:10]
    batch = joint.data(clean, partial, keys, "partial", band)
    return clean, partial, batch, keys, band


def strong_head(encoder="gru", arm="joint"):
    """A head with a decisive gain so that strict declarations exist on the toy panel."""
    t.manual_seed(3)
    net = joint.Head(encoder, arm)
    with t.no_grad():
        net.head.weight.mul_(0.0)
        net.head.bias.copy_(t.tensor([1.5, 0., 0.4, .2, .3, -.2, 1.0, .5, 2., 3.]))
    return net.eval()


def test_nesting_under_refinement(panel):
    clean, partial, d, keys, band = panel
    refined = refinement.refine_batch(d)
    assert len(refined["old"]) > 0
    # Cycle intervals nest: refinements() itself raises on any expansion, so re-derive it here.
    result = refinement.refinements(d)
    assert (result["lo"] >= d["lo"].numpy()[result["idx"]] - joint.TOL).all()
    assert (result["hi"] <= d["hi"].numpy()[result["idx"]] + joint.TOL).all()
    for encoder in ("gru", "attention"):
        for arm in joint.CFG["arms"]:
            net = strong_head(encoder, arm) if arm != "rational" else joint.Head(encoder, arm).eval()
            assert refinement.verify(net, d, refined) == 0
            audit = refinement.audit(net, d, refined)
            assert audit["non_nested"] == 0 and audit["largest_expansion"] <= joint.TOL
    # Control pole: a refinement that is not a narrowing is detected, not waved through.
    wider = dict(refined, lo=refined["lo"] - 1.0, hi=refined["hi"] + 1.0)
    assert refinement.verify(strong_head(), d, wider) > 0
    # An admissible disclosure that widens the box is refused loudly.
    broken = dict(d, lo=d["lo"] + 5.0)
    with pytest.raises(AssertionError, match="expanded"):
        refinement.refinements(broken)
    # Re-encoding the full table gives the same structural map as the masked release.
    net = strong_head()
    full = joint.data(clean, partial, keys, "full", band)
    templates = len(releases.bank(partial))
    with t.no_grad():
        again = net(full, full["truth"]).repeat_interleave(templates)
        first = net(d, d["truth"])
    t.testing.assert_close(first, again)
    # The direct midpoint solve certifies the exact Cayley range and the storage balance.
    state = t.tensor([[1.0, 2.0], [-2.0, 1.0], [0.3, -1.5]])
    drive = t.tensor([[0.0, 0.0], [0.3, -0.1], [0.8, 1.2]])
    read = t.tensor([[0.0, 1.0], [1.0, 0.5], [0.2, 0.9]])
    decay = t.tensor([[0.0, 0.0], [0.4, 0.8], [1.2, 0.1]])
    offset, gain = t.tensor([0.3, -0.2, -1.4]), t.tensor([3.0, 1.1, -2.3])
    lo, hi = t.tensor([-1.0, -2.0, 0.5]), t.tensor([2.5, 3.0, 4.0])
    system = (state, drive, read, decay, offset, gain)
    low, high = cayley.envelope(lo, hi, *system)
    direct_low, direct_high = refinement.direct_range(lo, hi, system)
    t.testing.assert_close(direct_low, low, rtol=0, atol=1e-8)
    t.testing.assert_close(direct_high, high, rtol=0, atol=1e-8)
    assert refinement.storage_residual(t.tensor([1.3, -.4, 2.0]), state, drive, decay, offset, gain).max() < 1e-13
    # The interior maximum of 2k/(1+k^2) over [0.5, 2] is found by the direct solve, not just the endpoints.
    fixture = (t.tensor([[1., 0.]]), t.zeros(1, 2), t.tensor([[0., 1.]]), t.zeros(1, 2), t.zeros(1), t.tensor([2.]))
    _, top = refinement.direct_range(t.tensor([.5]), t.tensor([2.]), fixture)
    assert top.item() == pytest.approx(1.0, abs=1e-9)


def test_strict_sign_retained(panel):
    clean, partial, d, keys, band = panel
    net = strong_head()
    with t.no_grad():
        lo, hi = net(d)
        delta = joint.decision(d, lo, hi)
        truth = net(d, d["truth"])
    flip, erased = refinement.retractions(delta, truth)
    issued = delta.abs() > joint.TOL
    assert issued.sum() > 0  # the fixture does contain strict declarations
    # Inside the assumed box no issued sign is reversed or erased.
    assert not (flip & d["inside"]).any() and not (erased & d["inside"]).any()
    # After every admissible refinement the declared sign is kept (same sign, nonzero).
    refined = refinement.refine_batch(d)
    ix = refined["old"]
    with t.no_grad():
        new_lo, new_hi = net(refined)
        refined_d = dict(d, lo=refined["lo"], hi=refined["hi"], index=refined["index"],
                         valid=d["valid"][ix])
        new_delta = joint.decision(refined_d, new_lo, new_hi)
    kept = issued[ix]
    assert kept.any()
    assert (new_delta[kept] * delta[ix][kept] > 0).all()
    # Retractions are counted correctly: zero is an erasure, never a flip or an abstention.
    flips, erasures = refinement.retractions(t.tensor([-2., 1., 1., 0., 1.]), t.tensor([2., 0., -.4, 2., 1.]))
    assert flips.tolist() == [True, False, True, False, False]
    assert erasures.tolist() == [False, True, False, False, False]
    # Outside the box a retraction can occur and is reported, not hidden.
    outside = refinement.retractions(t.tensor([1.]), t.tensor([-1.]))
    assert bool(outside[0][0])
    sign = refinement.classify(np.array([.5, -2., -1., 7., 0.]), np.array([1., -1., 1., 8., 0.]),
                               np.array([True, True, True, False, True]))
    np.testing.assert_array_equal(sign, [1., -1., np.nan, np.nan, 0.])  # straddling or invalid: no strict claim
