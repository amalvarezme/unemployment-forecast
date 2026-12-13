"""E4. Shared hidden-feature masks and equally weighted predictive mixtures."""
from contextlib import ExitStack, contextmanager
import hashlib
import json
import math

import numpy as np
import torch
from torch import nn

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v03.md",
    "sections": ["E4"],
    "experiments": ["E4"],
    "invariants": ["locked_hidden_features_and_coalitions", "total_variance_crps_and_quantiles",
                   "attribution_dispersion_and_interval_score"],
}

DROP = .10


def _mask_hook(keys, layer):
    """Generate each row independently of chunk size, reuse it for every call."""
    raw = [hashlib.sha256(layer+k).digest() for k in keys]
    mask = None

    def apply(module, inputs, output):
        nonlocal mask
        if output.ndim != 2 or output.shape[0] % len(keys):
            raise ValueError("mask keys must tile the leading dimension in coalition-major order")
        if mask is None:
            # SHAKE gives a reproducible, extensible bit stream with no global RNG.
            width = output.shape[1]
            data = b''.join(hashlib.shake_256(seed).digest(4*width) for seed in raw)
            keep = np.frombuffer(data, dtype='<u4').reshape(len(keys), width) >= DROP*2**32
            mask = torch.as_tensor(keep, dtype=output.dtype, device=output.device)/(1.-DROP)
        return (output.reshape(-1, *mask.shape)*mask).reshape_as(output)
    return apply


@contextmanager
def locked(net, keys):
    """One mask set per trajectory; never hook the core or the observation head."""
    encoded = [json.dumps(k, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()
               for k in keys]
    if not encoded:
        raise ValueError("empty mask batch")
    with ExitStack() as stack:
        for name in ('encoder', 'decoder'):
            shell = getattr(net, name, None)
            if not isinstance(shell, nn.Sequential):
                raise ValueError("E4 requires a nonlinear encoder and decoder")
            for i, layer in enumerate(shell):
                if isinstance(layer, nn.Tanh):
                    hook = _mask_hook(encoded, f'{name}:{i}:'.encode())
                    stack.callback(layer.register_forward_hook(hook).remove)
        yield net


def _samples(values):
    a = np.asarray(values, dtype=np.float64)
    if a.ndim < 2 or not a.size or not np.isfinite(a).all():
        raise ValueError("expected finite, nonempty [members, draws, ...] samples")
    return a


def attribution_summary(values):
    """Treat draws as nested in members, never as independent experimental units."""
    a = _samples(values)
    both = (0, 1)
    lo, hi = np.quantile(a, [.05, .95], axis=both)
    info = dict(mean=a.mean(both), lo=lo, hi=hi, width=hi-lo,
                positive=(a > 0).mean(both), negative=(a < 0).mean(both),
                zero=(a == 0).mean(both), member_var=a.mean(1).var(0),
                mask_var=a.var(1).mean(0),
                absolute_quantiles=np.quantile(abs(a), [.05, .50, .95], axis=both))
    if a.ndim == 2:
        return {key: value.tolist() for key, value in info.items()}
    return info


def interval_score(y, lower, upper, level):
    """Central interval score; missing and unbounded sets must be counted separately."""
    y, lo, hi = np.broadcast_arrays(y, lower, upper)
    if not 0 < level < 1 or (lo > hi).any() or not all(np.isfinite(x).all() for x in (lo, hi, y)):
        raise ValueError("expected a finite ordered interval and valid nominal coverage")
    return hi-lo+2/(1-level)*(np.maximum(lo-y, 0.)+np.maximum(y-hi, 0.))


def _absolute(delta, sd):
    z = delta/sd
    return delta*torch.erf(z/math.sqrt(2)) + sd*math.sqrt(2/math.pi)*torch.exp(-.5*z.square())


def mixture(means, sigmas, target):
    """Exact CRPS and central quantiles of the mixture, not of a moment-matched normal."""
    a = _samples(means)
    if a.ndim != 2 or not math.isfinite(target):
        raise ValueError("one case per mixture")
    s = np.asarray(sigmas, dtype=np.float64)
    if s.shape == (len(a),):
        s = s[:, None]
    s = np.broadcast_to(s, a.shape)
    if not np.isfinite(s).all() or (s <= 0).any():
        raise ValueError("invalid observation scale")
    terms = dict(observation=float(np.mean(s*s)), member=float(a.mean(1).var()),
                 mask=float(a.var(1).mean()))
    mu, sd = (torch.tensor(z.flatten(), dtype=torch.float64) for z in (a, s))
    single = _absolute(mu-target, sd).mean()
    pair = _absolute(mu[:, None]-mu, torch.hypot(sd[:, None], sd)).mean()
    probs = mu.new_tensor([.025, .1, .9, .975])[:, None]
    left, right = (mu-10*sd).min().expand_as(probs), (mu+10*sd).max().expand_as(probs)
    for _ in range(56):
        mid = (left+right)*.5
        cdf = torch.special.ndtr((mid-mu)/sd).mean(1, keepdim=True)
        left, right = torch.where(cdf < probs, mid, left), torch.where(cdf < probs, right, mid)
    endpoints = ((left+right)*.5).flatten().tolist()
    return dict(forecast=float(a.mean()), variance=terms, spread=math.sqrt(sum(terms.values())),
                crps=float(single-pair*.5), raw_intervals={'80': endpoints[1:3],
                    '95': [endpoints[0], endpoints[-1]]})
