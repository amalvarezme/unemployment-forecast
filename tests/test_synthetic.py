"""Level 3 - synthetic evidence: seeded fixtures whose ground truth is known by construction."""

import numpy as np

from Unemployment_Forecast import bottleneck
from Unemployment_Forecast_Benchmark import fixtures


def test_fixtures_are_frozen_and_reproducible():
    cases, digest = fixtures.e5_cases()
    again, other = fixtures.e5_cases()
    assert digest == other == fixtures.checksum(cases)
    assert [c["name"] for c in cases] == [c["name"] for c in again]
    assert len(cases) == 7 + 3 * 200
    assert fixtures.GENERATOR_SEEDS == (9101, 9102, 9103)
    changed = [dict(cases[0], totals=cases[0]["totals"] + 1)] + cases[1:]
    assert fixtures.checksum(changed) != digest


def test_generated_feasible_boxes_are_compatible_and_the_others_are_not():
    for seed in fixtures.GENERATOR_SEEDS:
        batch = fixtures.generated(seed, 20)
        feasible = [c for c in batch if "-feasible-" in c["name"]]
        broken = [c for c in batch if "-incompatible-" in c["name"]]
        assert len(feasible) == len(broken) == 20
        for group, expected in ((feasible, True), (broken, False)):
            _, _, ok = bottleneck.interval(*fixtures.stack(group))
            assert np.asarray(ok).all() == expected and np.asarray(ok).any() == expected
