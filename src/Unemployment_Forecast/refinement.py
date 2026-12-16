"""Nested disclosure and re-encoding audit of the strict declaration (Eq. 6, H5).

Ported from `datasets/ia-hln-v4/check_release.py` (cycle audit and the
single-cell refinements) and `experiment.py` (`refine_batch`, `verify`,
`reversals`), plus new code: a direct midpoint solve of the latent step that
does not use the Cayley closed form, evaluated at a dense grid and refined
around the grid's extrema, to certify the exact response range of Eq. 5.

A refinement reveals one more compatible entry at a time (ex post, hidden
answers are used only to test nesting, never to choose an assertion). Under
the assumed box the cycle interval cannot widen, the structural map does not
change when the table is re-encoded, and a strict sign is retained. A strict
correction that becomes zero is an erasure, never a successful abstention.
"""

from __future__ import annotations

import numpy as np
import torch as t

from . import bottleneck
from .joint import TOL, decision

__provenance__ = {
    "revision": "research-concept-hamiltonian-informed-neural-forecasting-of-unemployment-r13.md",
    "sections": ["Model"],
    "equations": ["6"],
    "invariants": ["nesting_under_refinement", "strict_sign_retained"],
}


def direction(z):
    """Sign of a cycle value, with |z| <= tolerance read as zero."""
    return np.where(abs(z) > TOL, np.sign(z), 0.)


def classify(low, high, valid):
    """Strict (+1/-1), zero (0) or abstention (NaN) of a cycle interval."""
    sign = np.full(len(low), np.nan)
    sign[(abs(low) <= TOL) & (abs(high) <= TOL)] = 0
    sign[low > TOL] = 1
    sign[high < -TOL] = -1
    sign[~valid] = np.nan
    return sign


def refinements(d):
    """Every admissible single-cell disclosure of the hidden answers, ex post."""
    missing = np.isnan(d["shown"]) & np.isfinite(d["actual"])
    idx, rows, cols = np.nonzero(missing & d["valid"].numpy()[:, None, None])
    visible = d["shown"][idx].copy()
    visible[np.arange(len(idx)), rows, cols] = d["actual"][idx, rows, cols]
    lo, hi, ok = bottleneck.interval(visible, *[x[idx] for x in d["box"]])
    if (d["inside"].numpy()[idx] & ~ok).any():
        raise AssertionError("An admissible disclosure became infeasible")
    ind = idx[ok]
    if (lo[ok] < d["lo"].numpy()[ind] - TOL).any() or (hi[ok] > d["hi"].numpy()[ind] + TOL).any():
        raise AssertionError("Revealing a cell expanded the feasible cycle range")
    return dict(idx=ind, lo=lo[ok], hi=hi[ok], incompatible=int((~ok).sum()))


def refine_batch(d):
    """The batch of refined releases: same history and country, narrower cycle interval."""
    result = refinements(d)
    idx = result["idx"]
    return dict(x=d["x"], country=d["country"], index=d["index"][idx], old=idx,
                lo=t.tensor(result["lo"]), hi=t.tensor(result["hi"]),
                incompatible=result["incompatible"])


@t.no_grad()
def verify(net, d, refined):
    """Count response ranges that fail to nest under a refinement (should be zero)."""
    net.eval()
    lo, hi = net(d)
    new_lo, new_hi = net(refined)
    ix = refined["old"]
    return int(((new_lo < lo[ix] - TOL) | (new_hi > hi[ix] + TOL)).sum())


def retractions(delta, truth):
    """Reversals and erasures of issued corrections against the re-encoded effect.

    A strict correction that becomes zero counts as an erasure, never as a
    successful abstention.
    """
    issued = delta.abs() > TOL
    return (issued & (truth.abs() > TOL) & (delta * truth < 0),
            issued & (truth.abs() <= TOL))


@t.no_grad()
def audit(net, d, refined=None):
    """Event counts of the nested-disclosure table for one fitted network."""
    net.eval()
    lo, hi = net(d)
    delta = decision(d, lo, hi)
    # Reveal the measured cycle only after the correction was selected.
    effect = net(d, d["truth"])
    flip, erased = retractions(delta, effect)
    issued = delta.abs() > TOL
    inside = d["inside"]
    refined = refined or refine_batch(d)
    non_nested = verify(net, d, refined)
    ix = refined["old"]
    new_lo, new_hi = net(refined)
    expansion = t.maximum(t.maximum(lo[ix] - new_lo, new_hi - hi[ix]), t.zeros(len(ix)))
    return dict(compatible=int(d["valid"].sum()), strict=int(issued.sum()),
                reversals=int(flip.sum()), erasures=int(erased.sum()), non_nested=non_nested,
                out_of_box=int((issued & ~inside & d["known"]).sum()),
                inside_retractions=int(((flip | erased) & inside).sum()),
                largest_expansion=float(expansion.max()) if len(ix) else 0.0,
                incompatible=refined["incompatible"], admissible=len(ix))


# ---------------------------------------------------------------- direct midpoint solve
def direct_step(k, state, drive, decay, offset, gain):
    """Solve (I - A/2) z' = (I + A/2) z + u with A = J(k) - D, by a linear solve."""
    a = offset + gain * k
    flat = t.stack((-decay[..., 0].expand_as(a), -a, a, -decay[..., 1].expand_as(a)), dim=-1)
    half = flat.reshape(*a.shape, 2, 2) / 2
    eye = t.eye(2, dtype=state.dtype)
    rhs = (eye + half) @ state.unsqueeze(-1) + drive.unsqueeze(-1)
    return t.linalg.solve(eye - half, rhs).squeeze(-1)


def direct_response(k, state, drive, read, decay, offset, gain):
    """d(k) = r'(z'(k) - z'(0)) from two direct solves; no closed form, no roots."""
    here = direct_step(k, state, drive, decay, offset, gain)
    base = direct_step(t.zeros_like(k), state, drive, decay, offset, gain)
    return ((here - base) * read).sum(-1)


def storage_residual(k, state, drive, decay, offset, gain):
    """|H(z') - H(z) - (-m'Dm + m'u)|, the skew term doing no work (Eq. 4)."""
    step = direct_step(k, state, drive, decay, offset, gain)
    mid = (state + step) / 2
    change = (step.square() - state.square()).sum(-1) / 2
    return (change - (mid * drive - decay * mid.square()).sum(-1)).abs()


def direct_range(lo, hi, system, size=2049, rounds=60):
    """Range of d over [lo, hi] from the direct solve: dense grid, then golden-section refinement.

    `system` is (state, drive, read, decay, offset, gain), batched like `lo`.
    Returns (minimum, maximum), shape of `lo`; independent of cayley.envelope.
    """
    grid = lo + (hi - lo) * t.linspace(0, 1, size, dtype=lo.dtype)[:, None]
    values = direct_response(grid, *system)
    ratio = (5 ** .5 - 1) / 2
    out = []
    for sign in (1., -1.):  # minimise sign * d
        best = (sign * values).argmin(dim=0)
        step = (hi - lo) / (size - 1)
        a = (grid.gather(0, best[None])[0] - step).clamp_min(lo)
        b = (grid.gather(0, best[None])[0] + step).clamp_max(hi)
        for _ in range(rounds):
            c, e = b - ratio * (b - a), a + ratio * (b - a)
            left = sign * direct_response(c, *system) < sign * direct_response(e, *system)
            b, a = t.where(left, e, b), t.where(left, a, c)
        refined = sign * direct_response((a + b) / 2, *system)
        out.append(sign * t.minimum(sign * values.gather(0, best[None])[0], refined))
    return out[0], out[1]
