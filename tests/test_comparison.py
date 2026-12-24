"""Statistics of E26 to E28 on hand-made errors, and the path deletion test on an additive model."""
import itertools

import numpy as np
import pytest

from Unemployment_Forecast import comparison as C
from Unemployment_Forecast import family_attribution as A


def errors(level, noise=0., seed=0):
    rng = np.random.default_rng(seed)
    return {(f"E{i:02d}", q): level + .01 * i + noise * rng.random() for i in range(12) for q in range(5)}


def test_paired_reads_the_shared_origins_and_counts_economies():
    a, b = errors(.3), errors(.5, .05)
    del b["E00", 0]
    r = C.paired(a, b)
    assert (r["n"], r["economies"], r["better"], r["rank_biserial"]) == (59, 12, 12, -1.)
    assert r["wilcoxon"] == pytest.approx(2 / 2 ** 12)
    assert r["economy"][1] < 0 and r["quarter"][1] < 0


def test_friedman_ranks_the_lowest_error_first_on_common_origins():
    r = C.friedman({"a": errors(.3), "b": errors(.5), "c": {k: v for k, v in errors(.4).items() if k[1] < 3}})
    assert r["ranks"] == {"a": 1., "c": 2., "b": 3.} and r["first"]["a"] == 12
    assert r["origins"] == 36 and r["p"] < 1e-4


def test_holm_is_applied_over_the_comparators():
    tests = [dict(p=.01), dict(p=.04), dict(p=.03)]
    C.holm(tests, "p")
    assert [t["p_holm"] for t in tests] == pytest.approx([.03, .06, .06])


def test_rank_correlation_resamples_whole_economies():
    x = np.arange(60.)
    r = C.rank_correlation(x, x ** 3, np.repeat([f"E{i}" for i in range(12)], 5))
    assert r["rho"] == pytest.approx(1.) and r["interval"] == pytest.approx([1., 1.]) and r["p"] < .002


def test_path_deletion_ranks_groups_over_the_whole_path():
    effect = np.array([[4., 0, 0, 0], [2., 2, 2, 2], [.1, .1, .1, .1]])           # means 1, 2 and 0.1
    v = {S: sum((effect[list(S)]), np.zeros(4))[None] for r in range(4) for S in itertools.combinations(range(3), r)}
    top, other = A.path_deletion(v, effect[:, None], 1)
    assert top == pytest.approx([2.]) and other == pytest.approx([(1. + .1) / 2])
