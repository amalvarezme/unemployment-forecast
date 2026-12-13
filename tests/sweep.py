"""Seeded independent E1 configurations. A sweep is evidence, not a proof."""

from __future__ import annotations

import torch

SWEEP_SIZE = 200
SWEEP_BASE = 0 * 10000


def configuration_seed(index: int) -> int:
    return SWEEP_BASE + index


def configuration(index: int) -> dict:
    """One reproducible configuration of the proposal's objects.

    Not `conftest.py`'s shared `rng` fixture: this is a plain function, never
    a collected pytest item, so it cannot receive a fixture at all -- and it
    needs a generator seeded per `index`, which the fixture's one fixed
    `SEED` does not provide anyway. The two stay separate on purpose.
    """
    seed = configuration_seed(index)
    rng = torch.Generator().manual_seed(seed)
    pair = torch.randn((2, 1+index%5, 2), generator=rng, dtype=torch.float64)
    return dict(seed=seed, state=pair[0], drivers=pair[1], dt=1/(2, 4, 8, 16)[index%4])


def sweep(size: int = SWEEP_SIZE):
    for index in range(size):
        yield configuration(index)
