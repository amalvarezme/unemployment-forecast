"""Closed-form response of one two-dimensional port-Hamiltonian midpoint step.

Ported unchanged from `datasets/ia-hln-v4/cayley.py`. With the midpoint
`m = (z' + z) / 2`, the step of Eq. 4 is `z' - z = (J(k) - D) m + u`, whose
solution is a Cayley transform. The readout change from the zero-cycle
forecast is `d(k) = f(x(k)) - f(x(0))` with `f(x) = (A + B x) / (1 + x^2)`
(Eq. 5), and the exact range over a cycle interval evaluates both endpoints
and every admissible stationary point, the roots of `B - 2 A x - B x^2 = 0`.
The skew term `J(k)` does no work, which is the storage balance
`H(z') - H(z) = -m^T D m + m^T u`.
"""

import torch
from torch import Tensor

__provenance__ = {
    "revision": "research-concept-hamiltonian-informed-neural-forecasting-of-unemployment-r13.md",
    "sections": ["Model"],
    "equations": ["4", "5"],
    "invariants": ["skew_energy_balance", "exact_range_contains_grid"],
}


def _coefficients(
    state: Tensor, drive: Tensor, read: Tensor, decay: Tensor, offset: Tensor, gain: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    alpha, beta = (1 + decay / 2).unbind(dim=-1)
    b1, b2 = (state + drive / 2).unbind(dim=-1)
    r1, r2 = read.unbind(dim=-1)
    scale = alpha.sqrt() * beta.sqrt()
    even = 2 * (r1 * b1 / alpha + r2 * b2 / beta)
    odd = 2 * (r2 * b1 - r1 * b2) / scale
    return even, odd, offset / (2 * scale), gain / (2 * scale)


def _delta(k: Tensor, even: Tensor, odd: Tensor, x0: Tensor, slope: Tensor) -> Tensor:
    # Factor the baseline subtraction so tiny gain*k survives a nonzero offset.
    shift = slope * k
    x = x0 + shift
    return (shift / (1 + x.square())) * (
        odd * (1 - x * x0) - even * (x + x0)
    ) / (1 + x0.square())


def response(
    k: Tensor, state: Tensor, drive: Tensor, read: Tensor, decay: Tensor,
    offset: Tensor, gain: Tensor,
) -> Tensor:
    """Return the delta from k=0 for each row in a float64 batch.

    k, offset and gain have shape [N]; the other inputs are [N, 2]. The
    caller supplies finite inputs and nonnegative diagonal decay.
    """
    return _delta(k, *_coefficients(state, drive, read, decay, offset, gain))


def envelope(
    lo: Tensor, hi: Tensor, state: Tensor, drive: Tensor, read: Tensor,
    decay: Tensor, offset: Tensor, gain: Tensor,
) -> tuple[Tensor, Tensor]:
    """Return the minimum and maximum response over each closed [lo, hi].

    Bounds have shape [N] and the caller supplies lo <= hi. An interior
    stationary location is detached; evaluated scores and endpoints retain
    gradients. Ties use the first candidate's derivative.
    """
    coeffs = _coefficients(state, drive, read, decay, offset, gain)
    with torch.no_grad():
        even, odd, x0, slope = coeffs
        # The stationary equation is odd*x**2 + 2*even*x - odd = 0.
        # Use the large-magnitude numerator and the product of roots (-1).
        q = -even - torch.copysign(torch.hypot(even, odd), even)
        one = torch.ones_like(q)
        roots = torch.stack((
            torch.where(odd != 0, q / torch.where(odd != 0, odd, one), 0),
            -odd / torch.where(q != 0, q, one),
        ))
        stationary = (roots - x0) / torch.where(slope != 0, slope, one)
        stationary = torch.where(slope != 0, stationary, lo)
        interior = torch.cat((stationary, torch.zeros_like(lo)[None]), dim=0)
    # Use actual endpoints for out-of-range candidates, keeping their gradients.
    interior = torch.where((lo < interior) & (interior < hi), interior, lo)
    candidates = torch.cat((lo[None], hi[None], interior), dim=0)
    values = _delta(candidates, *coeffs)
    return values.min(dim=0).values, values.max(dim=0).values
