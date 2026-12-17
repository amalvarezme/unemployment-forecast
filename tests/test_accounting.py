"""Accounting projections stay feasible; exact training leaves no violation (J1)."""

import numpy as np
import pytest
import torch as t

from Unemployment_Forecast import accounting

t.set_default_dtype(t.float64)


def raw_triplets(n=60, seed=5):
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.uniform(40, 80, n), rng.uniform(30, 80, n), rng.uniform(0, 25, n)])


def test_projection_feasible():
    raw = np.vstack([raw_triplets(), [[120., 130., 30.], [-5., -3., -2.], [0., 0., 0.], [100., 100., 100.]]])
    post = accounting.reconcile(raw)
    fixed = accounting.close(raw, np.clip(raw[:, 2], 0, 100))
    decoded = accounting.decoder_only(raw)
    for triplet in (post, fixed, decoded):
        assert np.isfinite(triplet).all()
        assert (triplet >= -1e-12).all() and (triplet <= 100 + 1e-12).all()
        assert accounting.gap(triplet).max() <= 1e-9
        assert accounting.violation_share(triplet) == 0.0
    # Fixed-U projection keeps U and is the nearest point at that U (random feasible competitors).
    u = np.clip(raw[:, 2], 0, 100)
    np.testing.assert_allclose(fixed[:, 2], u)
    rng = np.random.default_rng(1)
    for i in range(0, len(raw), 7):
        p = rng.uniform(0, 100, 400)
        other = np.column_stack([p, p * (1 - u[i] / 100)])
        best = np.linalg.norm(fixed[i, :2] - raw[i, :2])
        assert (np.linalg.norm(other - raw[i, :2], axis=1) >= best - 1e-9).all()
    # The nonlinear projection is the nearest feasible triplet: no grid point is closer.
    for i in range(0, 40, 5):
        grid_u = np.linspace(0, 100, 401)
        points = accounting.close(np.repeat(raw[i:i + 1], len(grid_u), 0), grid_u)
        distance = np.linalg.norm(points - raw[i], axis=1).min()
        assert np.linalg.norm(post[i] - raw[i]) <= distance + 1e-6
    # An infeasible raw triplet is moved; a feasible one is a fixed point.
    on_surface = np.array([[60., 54., 10.]])
    np.testing.assert_allclose(accounting.reconcile(on_surface), on_surface, atol=1e-9)
    assert accounting.gap(raw).max() > accounting.TOLERANCE
    # Decoder-only substitution leaves U untouched (an algebraic equality check).
    np.testing.assert_allclose(decoded[:, 2], np.clip(raw[:, 2], 0, 100))
    with pytest.raises(ValueError):
        accounting.reconcile(np.array([[1., 2.]]))


def toy_split(n, seed, countries=3):
    g = t.Generator().manual_seed(seed)
    x = t.randn(n, 4, 6, generator=g)
    base = t.stack([60 + 3 * t.randn(n, generator=g), 54 + 3 * t.randn(n, generator=g),
                    8 + 2 * t.rand(n, generator=g)], 1)
    u = (base[:, 2] + 1.5 * x[:, -1, 0]).clamp(0, 100)
    p = (base[:, 0] + .5 * x[:, -1, 1]).clamp(0, 100)
    y = t.stack([p, p * (1 - u / 100), u], 1)
    return dict(x=x, country=t.randint(0, countries + 1, (n,), generator=g), base=base, y=y)


@pytest.mark.parametrize("encoder", ["gru", "attention"])
def test_exact_training_zero_violation(encoder):
    train, val, test = toy_split(80, 0), toy_split(30, 1), toy_split(40, 2)
    results = {}
    for arm in accounting.ARMS:
        net, chosen, log = accounting.fit(train, val, encoder, arm, 801, 3, epochs=6)
        assert sum(r["selected"] for r in log) == 1
        assert min(log, key=lambda r: r["val_loss"])["selected"]
        with t.no_grad():
            results[arm] = accounting.forecast(net, test, arm).numpy()
        assert np.isfinite(results[arm]).all()
        assert (results[arm] >= 0).all() and (results[arm] <= 100).all()
    # Exact training and the fixed-U sensitivity close the identity at prediction; free does not.
    assert accounting.violation_share(results["exact"]) == 0.0
    assert accounting.violation_share(results["fixed_u"]) == 0.0
    assert accounting.gap(results["exact"]).max() <= 1e-9
    assert accounting.violation_share(results["free"]) > 0.0
    # The exact arm removes the active E readout; the fixed-U arm keeps both channels in the loss.
    grads = {}
    for arm in ("exact", "fixed_u"):
        t.manual_seed(0)
        net = accounting.LinkedHead(6, "gru", 3)
        (accounting.forecast(net, train, arm) - train["y"]).square().mean().backward()
        grads[arm] = net.head.weight.grad[1].abs().sum().item()
    assert grads["exact"] == 0.0 and grads["fixed_u"] > 0.0
    # The same seed gives the same initialisation to every arm (matched comparison).
    t.manual_seed(7)
    first = accounting.LinkedHead(6, "gru", 3).head.weight.clone()
    t.manual_seed(7)
    t.testing.assert_close(accounting.LinkedHead(6, "gru", 3).head.weight, first)
    with pytest.raises(ValueError):
        accounting.fit(train, val, "gru", "soft", 801, 3)


def test_validation_channels_are_post_step_errors_and_opt_in_only():
    train, val = toy_split(32, 15), toy_split(15, 17)
    plain, chosen, default = accounting.fit(train, val, "gru", "free", 801, 3, epochs=3)
    net, selected, history = accounting.fit(train, val, "gru", "free", 801, 3, epochs=3, channels=True)
    assert selected == chosen
    for previous, row in zip(default, history, strict=True):
        assert row.keys() - previous.keys() == {f"{stage}_{c}" for stage in ("loss", "val_loss") for c in "PEU"}
        assert all(previous[k] == row[k] for k in previous)
        assert np.mean([row[f"val_loss_{c}"] for c in "PEU"]) == pytest.approx(row["val_loss"])
    with t.no_grad():
        observed = accounting.forecast(net, val, "free")
        assert t.equal(observed, accounting.forecast(plain, val, "free"))
        expected = (observed - val["y"]).square().mean(0).tolist()
    assert [history[selected - 1][f"val_loss_{c}"] for c in "PEU"] == pytest.approx(expected)
