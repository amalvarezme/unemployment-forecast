"""Linked accounting: the labour identity, its projections and matched training (J1, E8).

Adapted from `datasets/flow-value-poc/rates.py` and the reconciliation of
`datasets/peer-coherence-pilot/networks.py` to the quarterly linked triplet
(P, E, U) in percent. The identity is `E = P (1 - U / 100)` (Eq. 6 builds the
coherent triplet this way); it is nonlinear in the rates, so no linear
hierarchy projection is used.

Three treatments share one encoder, one three-channel affine residual head
and one anchor, differing only in what reaches the loss:

* `free`: the raw triplet, bounded to the physical range;
* `exact`: E replaced by `P (1 - U / 100)` inside the loss and at prediction,
  which removes an active E readout;
* `fixed_u`: P and E projected jointly at the raw U inside the loss, which
  keeps both channels in the computation (the sensitivity of E8).

Post-processing applies a nearest feasible triplet (`reconcile`) or a
fixed-U projection (`close`) to a free forecast without retraining.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch as t
from torch import nn

from .encoders import Backbone

__provenance__ = {
    "revision": "research-concept-hamiltonian-informed-neural-forecasting-of-unemployment-r13.md",
    "sections": ["Model", "Data and evaluation"],
    "equations": ["6"],
    "invariants": ["projection_feasible", "exact_training_zero_violation"],
}

#: Accounting tolerance in percentage points (a rounding convention, not a margin).
TOLERANCE = 0.002
#: Locked matched-training settings (protocol v04, neural budget).
SETTINGS = dict(epochs=24, lr=0.005, decay=0.01, country_penalty=0.01)
ARMS = ("free", "exact", "fixed_u")


def gap(triplet):
    """Absolute gap |E - P (1 - U / 100)| of each (P, E, U) row, in pp."""
    p, e, u = (triplet[..., k] for k in range(3))
    return abs(e - p * (1 - u / 100))


def violation_share(triplet, tolerance=TOLERANCE):
    """Share of rows whose identity gap exceeds the tolerance."""
    return float(np.mean(np.asarray(gap(np.asarray(triplet, dtype=float))) > tolerance))


def decode(base, correction, arm="exact"):
    """Eq. 6: clip U after the correction, then close E by the identity.

    `unclosed` keeps the bounded raw E (a control, never the forecast).
    """
    p, e, u = base.unbind(-1)
    p = p.clamp(0, 100)
    u = (u + correction).clamp(0, 100)
    e = e.clamp(0, 100) if arm == "unclosed" else p * (1 - u / 100)
    return t.stack((p.expand_as(u), e.expand_as(u), u), -1)


def close(raw, u):
    """Euclidean projection of (P, E) holding unemployment fixed at `u` (rates in percent)."""
    raw = np.asarray(raw, dtype=float)
    a = 1 - np.asarray(u, dtype=float) / 100
    p = np.clip((raw[:, 0] + a * raw[:, 1]) / (1 + a * a), 0, 100)
    return np.stack([p, a * p, np.broadcast_to(u, p.shape)], axis=1)


def close_torch(raw, u):
    """Differentiable `close`."""
    a = 1 - u / 100
    p = ((raw[:, 0] + a * raw[:, 1]) / (1 + a * a)).clamp(0, 100)
    return t.stack([p, a * p, u], 1)


def reconcile(pred):
    """Nearest feasible triplet in squared percentage points (nonlinear projection).

    At fixed `T = 1 - U/100` the best participation fraction is
    `q = clip((a + b T) / (1 + T^2), 0, 1)`; the reduced problem in `T` is a
    quintic whose real roots, the boundaries and the stationary points of the
    branch transitions are all evaluated.
    """
    rates = np.asarray(pred, dtype=np.float64)
    if rates.ndim != 2 or rates.shape[1] != 3 or not np.isfinite(rates).all():
        raise ValueError("pred must be a finite (n, 3) array")
    result = np.empty_like(rates)
    for i, (a, b, u) in enumerate(rates / 100):
        c = 1 - u
        roots = np.polynomial.polynomial.polyroots([-c - a * b, 1 + a * a - b * b, -2 * c + a * b, 2, -c, 1])
        tau = np.r_[0, 1, c, (b + c) / 2, roots.real[np.abs(roots.imag) < 1e-8]]
        tau = tau[(tau >= 0) & (tau <= 1)]
        q = np.clip((a + b * tau) / (1 + tau * tau), 0, 1)
        j = np.argmin((q - a) ** 2 + (q * tau - b) ** 2 + (tau - c) ** 2)
        p, unemployment = 100 * q[j], 100 * (1 - tau[j])
        result[i] = p, p * (1 - unemployment / 100), unemployment
    return result


def decoder_only(raw):
    """Algebraic substitution on a free triplet: E from the identity, U untouched."""
    raw = np.asarray(raw, dtype=float)
    p, u = np.clip(raw[:, 0], 0, 100), np.clip(raw[:, 2], 0, 100)
    return np.stack([p, p * (1 - u / 100), u], axis=1)


class LinkedHead(nn.Module):
    """One encoder and one linear three-channel head for every arm.

    The country deviation is shrunk toward the shared encoder; an unseen
    economy uses zero. Each residual is added to its raw OLS prediction.
    """

    def __init__(self, features, encoder, countries):
        super().__init__()
        self.backbone = Backbone(features, encoder)
        self.deviation = nn.Embedding(countries + 1, 8, padding_idx=0)
        nn.init.zeros_(self.deviation.weight)
        self.head = nn.Linear(8, 3)

    def raw(self, d):
        h = self.backbone.encode(d["x"])[:, -1] + self.deviation(d["country"])
        return d["base"] + self.head(h)


def forecast(net, d, arm):
    """The arm's triplet: bounded raw, exact identity, or fixed-U projection."""
    raw = net.raw(d).clamp(0, 100)
    if arm == "free":
        return raw
    if arm == "exact":
        p, _, u = raw.unbind(1)
        return t.stack([p, p * (1 - u / 100), u], 1)
    if arm == "fixed_u":
        return close_torch(raw, raw[:, 2])
    raise ValueError(f"arm must be one of {ARMS}")


def fit(train, val, encoder, arm, seed, countries, epochs=SETTINGS["epochs"], features=None, channels=False):
    """Full-batch AdamW with validation triplet MSE; the earliest epoch wins ties.

    `train` and `val` are dicts with `x` [n, steps, features], `country`
    [n], `base` [n, 3] and `y` [n, 3]. Returns (net, selected epoch, log).
    `channels` adds the three supervised terms (P, E and U squared error) to
    each log row for training and post-step validation; recording them does not change the fit.
    """
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    t.manual_seed(seed)
    net = LinkedHead(features or train["x"].shape[-1], encoder, countries)
    optimizer = t.optim.AdamW(net.parameters(), lr=SETTINGS["lr"], weight_decay=SETTINGS["decay"])
    best, chosen, state, log = float("inf"), 0, None, []
    for epoch in range(1, epochs + 1):
        net.train()
        optimizer.zero_grad()
        squared = (forecast(net, train, arm) - train["y"]).square()
        fit_loss = squared.mean(1).mean()
        penalty = SETTINGS["country_penalty"] * net.deviation.weight.square().mean()
        (fit_loss + penalty).backward()
        optimizer.step()
        net.eval()
        with t.no_grad():
            validation = (forecast(net, val, arm) - val["y"]).square()
            score = validation.mean().item()
        if not np.isfinite(score):
            raise ValueError("Invalid validation forecast")
        log.append(dict(epoch=epoch, loss_data=fit_loss.item(), loss_penalty=penalty.item(),
                        val_loss=score, selected=False))
        if channels:
            log[-1].update({f"loss_{c}": squared[:, k].mean().item() for k, c in enumerate("PEU")})
            log[-1].update({f"val_loss_{c}": validation[:, k].mean().item() for k, c in enumerate("PEU")})
        if score < best:
            best, chosen, state = score, epoch, deepcopy(net.state_dict())
    log[chosen - 1]["selected"] = True
    net.load_state_dict(state)
    return net, chosen, log
