"""GRU and single-block Transformer encoders of the historical window (Eq. 4).

Ported from `datasets/ia-hln-pilot/iahln.py`. The encoder turns the completed
tables through q-2 (plus, for the v3 comparator only, a mask-aware row for
the disclosed table) into the hidden vector that generates the latent state,
drive, readout, decay, offset and gain of Eq. 4. Width 8, two attention heads,
no dropout, as locked by protocol v04.

`mask_aware` is the one place where hidden cells are replaced: the encoder
never sees the value behind a mask, only a carried value and an indicator.
"""

from __future__ import annotations

import torch as t
from torch import nn

__provenance__ = {
    "revision": "research-concept-hamiltonian-informed-neural-forecasting-of-unemployment-r13.md",
    "sections": ["Model"],
    "equations": ["4"],
    "invariants": ["encoder_respects_mask"],
}

WIDTH = 8
HEADS = 2
FEEDFORWARD = 16
KINDS = ("gru", "attention")


class Backbone(nn.Module):
    """Shared window encoder: linear embedding, learned positions, GRU or attention."""

    def __init__(self, features: int, encoder: str):
        super().__init__()
        if encoder not in KINDS:
            raise ValueError(f"encoder must be one of {KINDS}")
        self.recurrent = encoder == "gru"
        self.embed = nn.Linear(features, WIDTH)
        self.position = nn.Parameter(.02 * t.randn(1, 8, WIDTH))
        self.encoder = (nn.GRU(WIDTH, WIDTH, batch_first=True) if self.recurrent else
                        nn.TransformerEncoderLayer(WIDTH, HEADS, FEEDFORWARD, dropout=0., batch_first=True))

    def encode(self, inputs):
        """Hidden states [n, steps, width]; attention sees only this window."""
        h = self.encoder(self.embed(inputs) + self.position[:, -inputs.size(1):])
        return h[0] if self.recurrent else h


class IAHLN(Backbone):
    """Backbone plus the four-channel generator of the v3 comparator's dynamics."""

    def __init__(self, features: int, encoder: str, arm: str):
        super().__init__(features, encoder)
        self.arm = arm
        self.observable = nn.Linear(WIDTH, 4)
        self.port = nn.Linear(WIDTH, 4)
        self.generator = nn.Parameter(.08 * t.randn(4, 4))

    def dynamics(self):
        raw = self.generator
        j = (raw - raw.T) / 2
        r = t.diag(nn.functional.softplus(raw.diag()))
        eye = t.eye(4, dtype=raw.dtype, device=raw.device)
        if self.arm == "free":
            return None, None, .5 * eye + raw, eye
        if self.arm == "damped":
            j = j * 0
        half = (j - r) / 2
        inv = t.linalg.solve(eye - half, eye)
        return j, r, inv @ (eye + half), inv


def mask_aware(values, hidden, carry):
    """Replace hidden entries by the carried value and return the indicator.

    `values` and `carry` share a shape; `hidden` is boolean. The result keeps
    no information about the hidden value: only `carry` and the flag.
    """
    values, carry = t.as_tensor(values), t.as_tensor(carry)
    hidden = t.as_tensor(hidden, dtype=t.bool)
    return t.where(hidden, carry, t.nan_to_num(values)), hidden.to(carry.dtype)
