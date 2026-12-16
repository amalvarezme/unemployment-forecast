"""Joint declaration (Eq. 6) and learning objective (Eq. 7)."""

import numpy as np
import pytest
import torch as t

from fixtures import write_source
from Unemployment_Forecast import accounting, joint, releases

t.set_default_dtype(t.float64)
t.set_num_threads(1)


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    path = tmp_path_factory.mktemp("joint") / "cells.csv.gz"
    write_source(path)
    clean, partial = releases.load(path)
    parts = releases.windows(clean, partial)
    band = joint.calibrate(clean)
    return clean, partial, parts, band


def tensor(*values):
    return t.tensor(values, dtype=t.float64)


def test_declaration_clipped_and_coherent(panel):
    # Hand-built rows: positive, negative, straddling, invalid and a cycle interval spanning zero.
    d = dict(lo=tensor(.5, -3., .5, .5, -1.), hi=tensor(2., -.5, 2., 2., 1.),
             valid=t.tensor([True, True, True, False, True]),
             base=t.tensor([[60., 54., 99.9], [60., 54., .1], [60., 54., 8.], [60., 54., 8.], [60., 54., 8.]]))
    lo, hi = tensor(.3, -2., -.1, .3, .3), tensor(1.4, -.4, .2, 1.4, .9)
    delta = joint.decision(d, lo, hi)
    # Closest to zero: lo when positive, hi when negative, zero when the range straddles zero,
    # zero for an incompatible release or a cycle interval containing zero.
    np.testing.assert_allclose(delta.numpy(), [.3, -.4, 0., 0., 0.])
    triplet = joint.forecast(d, delta).numpy()
    np.testing.assert_allclose(triplet[:, 2], [100., 0., 8., 8., 8.])  # clipped before use
    np.testing.assert_allclose(triplet[:, 1], triplet[:, 0] * (1 - triplet[:, 2] / 100))
    assert accounting.gap(triplet).max() <= 1e-12
    # Tolerance: a sign within 1e-9 of zero is not a declaration.
    near = dict(lo=tensor(5e-10), hi=tensor(1.), valid=t.tensor([True]), base=t.tensor([[60., 54., 8.]]))
    assert joint.decision(near, tensor(1.), tensor(2.)).item() == 0.0
    # On a seeded panel every decision lies in the range and every forecast is coherent.
    clean, partial, parts, band = panel
    batch = joint.data(clean, partial, parts["test"][:8], "partial", band)
    for encoder in ("gru", "attention"):
        for arm in ("joint", "linear", "rational"):
            t.manual_seed(1)
            net = joint.Head(encoder, arm).eval()
            with t.no_grad():
                low, high = net(batch)
                c = joint.decision(batch, low, high)
            issued = c != 0
            assert (c[~batch["valid"]] == 0).all()
            assert (c[issued] >= low[issued] - 1e-12).all() and (c[issued] <= high[issued] + 1e-12).all()
            straddles = (low <= 0) & (high >= 0)
            assert (c[straddles] == 0).all()
            out = joint.forecast(batch, c).numpy()
            assert (out[:, 2] >= 0).all() and (out[:, 2] <= 100).all()
            assert accounting.gap(out).max() <= 1e-9


def test_loss_weights_fixed(panel, monkeypatch):
    assert joint.WORST_WEIGHT == 0.25 and joint.COUNTRY_PENALTY == 0.01 and joint.CFG["robust"] == 0.25
    err, delta = tensor(.5, -1., 0.), tensor(.2, 0., -.3)
    lo, hi = tensor(-.4, -.2, -.1), tensor(.6, .9, .1)
    deviation = tensor(1., -2., 3.)
    expected = (.75 * (err + delta).square()
                + .25 * t.maximum((err + lo).square(), (err + hi).square())).mean() + .01 * 14 / 3
    t.testing.assert_close(joint.structural_loss(err, delta, lo, hi, deviation, .25), expected)
    # alpha = 0 is the plain supervised loss: the erm control of the protocol.
    t.testing.assert_close(joint.structural_loss(err, delta, lo, hi, deviation, 0.),
                           (err + delta).square().mean() + .01 * 14 / 3)
    # Learned mixing is impossible: no parameter of the head is a weight of the loss.
    names = [n for n, _ in joint.Head("gru", "joint").named_parameters()]
    assert not any("lambda" in n or "alpha" in n or "robust" in n for n in names)
    # fit passes exactly these weights, and none other, for every arm.
    clean, partial, parts, band = panel
    train = joint.data(clean, partial, parts["train"][:12], "fit", band)
    val = joint.data(clean, partial, parts["val"][:6], "fit", band)
    seen = []
    real = joint.structural_loss
    monkeypatch.setattr(joint, "structural_loss",
                        lambda *args: (seen.append(args[-1]), real(*args))[1])
    for arm, alpha in (("joint", .25), ("pooled", .25), ("static", .25), ("rational", .25),
                       ("linear", .25), ("erm", 0)):
        seen.clear()
        net, chosen = joint.fit(train, val, "gru", arm, 801, epochs=2)
        assert seen == [alpha, alpha] and 1 <= chosen <= 2
