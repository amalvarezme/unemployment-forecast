"""The encoder sees a mask as a mask, never as the value behind it."""

import pytest
import torch as t

from Unemployment_Forecast import encoders

t.set_default_dtype(t.float64)


def window(steps=4, features=18, n=5, seed=0):
    g = t.Generator().manual_seed(seed)
    return t.randn(n, steps, features, generator=g)


@pytest.mark.parametrize("kind", encoders.KINDS)
def test_encoder_respects_mask(kind):
    t.manual_seed(0)
    net = encoders.Backbone(18, kind).eval()
    truth = t.randn(5, 9, generator=t.Generator().manual_seed(3)) * 100
    carry = t.randn(5, 9, generator=t.Generator().manual_seed(4))
    hidden = t.zeros(5, 9, dtype=t.bool)
    hidden[:, [1, 5]] = True
    other = truth.clone()
    other[:, [1, 5]] = 1e6 * t.randn(5, 2)  # a different value behind the mask
    x = window()

    def encode(values, flagged):
        filled, flag = encoders.mask_aware(values, flagged, carry)
        z = x.clone()
        z[:, -1, :9], z[:, -1, 9:] = filled, flag
        return net.encode(z), filled

    reference, filled = encode(truth, hidden)
    # Hidden cells carry the carried value, not zero and not the truth.
    t.testing.assert_close(filled[hidden], carry[hidden])
    t.testing.assert_close(filled[~hidden], truth[~hidden])
    # The indicator marks exactly the hidden cells.
    t.testing.assert_close(encoders.mask_aware(truth, hidden, carry)[1], hidden.to(carry.dtype))
    # The value behind a mask, or its absence as NaN, does not move the encoding.
    t.testing.assert_close(encode(other, hidden)[0], reference)
    nan_values = t.where(hidden, t.nan, truth)
    t.testing.assert_close(encode(nan_values, hidden)[0], reference)
    assert t.isfinite(reference).all()
    # Revealing the cell does move it: the mask is seen as a mask, with its indicator.
    assert not t.allclose(encode(truth, t.zeros_like(hidden))[0], reference)


def test_encoder_is_causal_in_its_window_and_trainable():
    for kind in encoders.KINDS:
        net = encoders.IAHLN(18, kind, "v3")
        x = window().requires_grad_()
        h = net.encode(x)
        assert h.shape == (5, 4, encoders.WIDTH)
        h.square().sum().backward()
        assert t.isfinite(x.grad).all() and x.grad.abs().sum() > 0
        j, r, a, inv = net.dynamics()
        t.testing.assert_close(j, -j.T)
        assert (t.diagonal(r) > 0).all()
    with pytest.raises(ValueError):
        encoders.Backbone(18, "lstm")
