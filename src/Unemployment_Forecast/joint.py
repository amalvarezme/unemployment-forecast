"""Release-invariant structural response, joint declaration and learning (Eq. 6-7).

Ported from `datasets/ia-hln-v4/joint.py`. The structural encoder sees only
the three completed tables through q-2, a shrunk country term and the lagged
stress proxy; the disclosed table enters only through the cycle interval
`[a, b]` of Eq. 3. The head produces the state, drive, readout, decay,
offset and gain of Eq. 4, and the exact response range `[l, h]` of Eq. 5
over that interval.

Eq. 6 issues a correction only when both intervals exclude zero, and then
the one closest to zero. The forecast triplet clips unemployment and closes
employment by the identity. Eq. 7 mixes the supervised error with the worst
conditional endpoint error, with fixed weights, and adds the country
penalty.
"""

from __future__ import annotations

import numpy as np
import torch as t
from torch import nn

from . import bottleneck, cayley, releases
from .accounting import decode
from .baselines import anchor, inputs
from .encoders import IAHLN

__provenance__ = {
    "revision": "research-concept-hamiltonian-informed-neural-forecasting-of-unemployment-r13.md",
    "sections": ["Model"],
    "equations": ["6", "7"],
    "invariants": ["declaration_clipped_and_coherent", "loss_weights_fixed"],
}

#: Locked structural settings (datasets/ia-hln-v4/plan.json; protocol v04 neural budget).
CFG = dict(seeds=(801, 802, 803), epochs=24, lr=0.005, families=("gru", "attention"),
           arms=("joint", "pooled", "static", "rational", "linear", "erm"),
           robust=0.25, calibration_q=0.99, calibration_before=2015, delta=0.02, tolerance=1e-9)
#: Eq. 7 weights: lambda for the worst conditional endpoint, and the country penalty.
WORST_WEIGHT = 0.25
COUNTRY_PENALTY = 0.01
TOL = CFG["tolerance"]
RING = np.array([[0, 1, -1], [-1, 0, 1], [1, -1, 0]])
IDS = {c: i + 1 for i, c in enumerate(sorted(releases.PEERS))}


def signed_sum(f):
    """The sum of the three net balances: the aggregate contrast that is *not* the cycle."""
    return (f * RING).sum((1, 2))


def calibrate(a):
    """Higher empirical 99th percentile of E, U and fractional total discrepancies, pre-2015 only."""
    gaps = []
    for (c, q), f in a.items():
        if c in IDS and q < 4 * CFG["calibration_before"] and (c, q - 1) in a:
            prev = a[c, q - 1].sum(0)
            gaps.append([*abs(f.sum(1)[:2] - prev[:2]), abs(f.sum() / prev.sum() - 1)])
    return np.quantile(gaps, CFG["calibration_q"], axis=0, method="higher")


def limits(last, band):
    """Row limits and total range of Eq. 1 around the last completed table."""
    prev = last.sum(1)
    total = prev.sum(1, keepdims=True) * np.array([[1 - band[2], 1 + band[2]]])
    low = np.column_stack((np.maximum(prev[:, :2] - band[:2], 0), np.zeros(len(prev))))
    high = np.column_stack((prev[:, :2] + band[:2], total[:, 1]))
    return low, high, total


def data(a, p, keys, mode, band, beta=None):
    """Batch of v4 examples; `mode` is partial, fit, full, natural or none."""
    h, v, y = releases.examples(a, p, keys)
    patterns = releases.bank(p)
    hide = releases.hide_pattern(patterns, len(v), mode)
    idx = np.arange(len(v)).repeat(hide.shape[1])
    shown = releases.mask_release(v[idx], hide.reshape(-1, 3, 3))
    cases = [keys[i] for i in idx]
    d = inputs(h[idx], shown, [q for _, q in cases])
    # Identical statistical anchor and carry policy to v3, independent of flow inference.
    base = anchor(d, beta=beta) if beta is not None else d["ref"]
    last = h[idx, -1]
    low, high, total = limits(last, band)
    lower, upper, valid = bottleneck.interval(shown, low, high, total)
    actual = v[idx]
    known = np.isfinite(actual).all((1, 2))
    rows = actual.sum(2)
    mass = rows.sum(1)
    inside = ((low <= rows) & (rows <= high)).all(1) & (total[:, 0] <= mass) & (mass <= total[:, 1])
    measured = np.where(known, bottleneck.current(actual), np.nan)
    complete = np.isfinite(shown).all((1, 2))
    lower[complete] = upper[complete] = bottleneck.current(shown[complete])
    valid[complete] = True
    inside[complete] = True
    if (inside & (~valid | (measured < lower - TOL) | (measured > upper + TOL))).any():
        raise ValueError("Missed feasible observed cycle")
    if (lower > upper + TOL).any():
        raise ValueError("Reversed interval")
    # Historical inputs are computed with the pending table absent.
    old = inputs(h, np.full_like(v, np.nan), [q for _, q in keys])["x"][:, :3, :9]
    return dict(keys=cases, x=old, index=t.tensor(idx), country=t.tensor([IDS.get(c, 0) for c, q in keys]),
                base=base, y=y[idx], lo=t.tensor(np.minimum(lower, upper)), hi=t.tensor(upper),
                valid=t.tensor(valid), inside=t.tensor(inside), known=t.tensor(known),
                truth=t.tensor(measured), actual=actual, shown=shown, last=last, box=(low, high, total))


class Head(nn.Module):
    """The country deviation is shrunk toward a shared encoder; unseen countries use zero."""

    def __init__(self, encoder, arm):
        super().__init__()
        self.arm = arm
        backbone = IAHLN(9, encoder, "ph")
        self.embed, self.position = backbone.embed, backbone.position
        self.encoder = backbone.encoder
        self.gru = encoder == "gru"
        self.deviation = nn.Embedding(len(IDS) + 1, 8, padding_idx=0)
        nn.init.zeros_(self.deviation.weight)
        self.head = nn.Linear(8, 10)

    def context(self, d):
        x = d["x"]
        encoded = self.encoder(self.embed(x) + self.position[:, -3:])
        h = (encoded[0] if self.gru else encoded)[:, -1]
        if self.arm != "pooled":
            h = h + self.deviation(d["country"])
        a = self.head(h)
        z, u, r, raw, params = a.split(2, dim=1)
        # Smooth, observable stress: absolute previous linked U movement in pp.
        stress = t.tanh(10 * (x[:, -1, 2] - x[:, -2, 2]).abs())
        if self.arm == "static":
            stress = stress * 0
        decay = nn.functional.softplus(raw + stress[:, None])
        offset = params[:, 0].tanh() + stress
        gain = 8 * (1 + .5 * params[:, 1].tanh())
        if self.arm == "rational":
            # Free numerator A, B and free center/slope, through the rational evaluator.
            z = t.stack([t.ones_like(stress), t.zeros_like(stress)], dim=1)
            return z, t.zeros_like(z), .1 * r.tanh(), t.zeros_like(z), params[:, 0], gain
        return z.tanh(), u.tanh(), .1 * r.tanh(), decay, offset, gain

    def forward(self, d, point=None):
        args = tuple(v[d["index"]] for v in self.context(d))
        if self.arm == "linear":
            slope = args[2][:, 0] * 10
            if point is not None:
                return point * slope
            a, b = d["lo"] * slope, d["hi"] * slope
            return t.minimum(a, b), t.maximum(a, b)
        if point is not None:
            return cayley.response(point, *args)
        return cayley.envelope(d["lo"], d["hi"], *args)


def decision(d, lo, hi):
    """Eq. 6's correction c: nonzero only if the cycle interval excludes zero.

    It is then the closest-to-zero endpoint of the response range: `lo` if the
    whole range is positive, `hi` if it is negative, zero if it straddles zero.
    Incompatible releases carry no declaration.
    """
    sign = (d["lo"] > TOL) | (d["hi"] < -TOL)
    safe = t.where(lo > TOL, lo, t.where(hi < -TOL, hi, 0.))
    return t.where(sign & d["valid"], safe, 0.)


def forecast(d, delta):
    """Coherent triplet of Eq. 6: U clipped to [0, 100], E closed by the identity."""
    return decode(d["base"], delta, "exact")


def employment_error(employment, shift):
    """E error through the identity at a U shift: P (1 - (u0 + shift) / 100) - y_E, P and u0 at the anchor."""
    p, u0, target = employment
    return p * (1 - (u0 + shift) / 100) - target


def structural_loss(err, delta, lo, hi, deviation, alpha, employment=None):
    """Eq. 7 with fixed weights: (1-a)(u0+c-y)^2 + a max{(u0+l-y)^2, (u0+h-y)^2} + 0.01 |dev|^2.

    `err` is `u0 - y` in percentage points; the country penalty is the mean
    squared embedding weight. `employment` = (P, u0, y_E) adds the squared
    employment error through E = P (1 - U / 100) to the selected and to each
    worst-endpoint term: the fixed-anchor training sensitivity, in which P and
    raw E stay the fitted regression channels (v04 E8).
    """
    mse = (err + delta).square()
    low, high = (err + lo).square(), (err + hi).square()
    if employment is not None:
        mse = mse + employment_error(employment, delta).square()
        low = low + employment_error(employment, lo).square()
        high = high + employment_error(employment, hi).square()
    worst = t.maximum(low, high)
    return ((1 - alpha) * mse + alpha * worst).mean() + COUNTRY_PENALTY * deviation.square().mean()


def matched_optimizer(parameters):
    """Locked v04 optimizer for the structural arms and their matched v3 fits."""
    return t.optim.AdamW(parameters, lr=CFG["lr"], weight_decay=.01)


def fit(tr, val, encoder, arm, seed, epochs=CFG["epochs"], log=None, employment=False):
    """Fit one arm; the earliest best validation U MAE wins. Returns (net, selected epoch).

    `log`, when a list, receives one row per epoch with the loss components of
    Eq. 7 -- point, worst endpoint and country embedding penalty -- their total
    and the validation score; recording them does not change the fit.
    `employment` adds the identity's employment error to the loss
    (`structural_loss`); selection stays on validation U MAE.
    """
    t.manual_seed(seed)
    net = Head(encoder, arm)
    opt = matched_optimizer(net.parameters())
    alpha = 0 if arm == "erm" else WORST_WEIGHT
    best = float("inf")
    for epoch in range(1, epochs + 1):
        net.train()
        opt.zero_grad()
        lo, hi = net(tr)
        err = tr["base"][:, 2] - tr["y"][:, 2]
        delta = decision(tr, lo, hi)
        extra = (tr["base"][:, 0].clamp(0, 100), tr["base"][:, 2], tr["y"][:, 1]) if employment else None
        if extra is None:
            risk = structural_loss(err, delta, lo, hi, net.deviation.weight, alpha)
        else:
            risk = structural_loss(err, delta, lo, hi, net.deviation.weight, alpha, employment=extra)
        if log is not None:
            with t.no_grad():
                worst = t.maximum((err + lo).square(), (err + hi).square())
                parts = dict(loss_point=((1 - alpha) * (err + delta).square()).mean().item(),
                             loss_endpoint=(alpha * worst).mean().item(),
                             loss_embedding=(COUNTRY_PENALTY * net.deviation.weight.square().mean()).item())
                if extra is not None:
                    parts["loss_employment"] = employment_error(extra, delta).square().mean().item()
        risk.backward()
        opt.step()
        net.eval()
        with t.no_grad():
            delta = decision(val, *net(val))
            score = (val["base"][:, 2] + delta - val["y"][:, 2]).abs().mean().item()
            if not np.isfinite(score):
                raise ValueError("Invalid validation forecast")
            if score < best:
                best, chosen = score, epoch
                weights = {k: v.clone() for k, v in net.state_dict().items()}
        if log is not None:
            log.append(dict(epoch=epoch, **parts, loss=risk.item(), val_loss=score, selected=False))
    if log is not None:
        log[len(log) - epochs + chosen - 1]["selected"] = True
    net.load_state_dict(weights)
    return net, chosen
