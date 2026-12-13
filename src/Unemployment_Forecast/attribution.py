"""Exact output Shapley decomposition for two future paths, conditional on history."""

__provenance__ = {
    "revision": "research-concept-hamiltonian-informed-neural-forecasting-of-unemployment-r08.md",
    "sections": ["Model"],
    "equations": ['8'],
    "invariants": ['two_driver_efficiency'],
}

import math

import torch


def shapley(empty, cpi, fx, full):
    """Average the two possible entry orders, horizon by horizon."""
    return ((cpi-empty + (full-fx))/2, (fx-empty + (full-cpi))/2)


def explain(net, history, drivers, indices, full, center, scale, median):
    """Replace only future paths, preserving history, decoder and factual rollout."""
    result = {}
    for name, reference in [("mean", torch.zeros_like(median)), ("median", median)]:
        values = []
        for subset in ((), (0,), (1,)):
            paths = reference.expand_as(drivers).clone()
            for i in subset:
                paths[..., i] = drivers[..., i]
            y = net.forecast(history, paths, paths.shape[1])[0, indices]
            values.append(center + scale*y)
        cpi, fx = shapley(*values, full)
        if not torch.allclose(cpi+fx, full-values[0], atol=1e-10, rtol=1e-10):
            raise ArithmeticError("output Shapley closure failed")
        result[name] = dict(baseline=values[0].tolist(), cpi=cpi.tolist(), fx=fx.tolist())
    return result


def agreement(pairs):
    """Count exact sign agreement and strict reversals; zero vs nonzero is neither."""
    n = same = flips = 0
    for a, b in pairs:
        if not math.isfinite(a) or not math.isfinite(b):
            raise ValueError("invalid attribution")
        n += 1
        same += int((a == b == 0) or (a > 0 and b > 0) or (a < 0 and b < 0))
        flips += int((a < 0 < b) or (a > 0 > b))
    return dict(n=n, agreement=same, flips=flips, agreement_rate=same/n if n else None,
                flip_rate=flips/n if n else None)
