import itertools

import numpy as np

from Unemployment_Forecast import closing as K


def additive(weights, n=5):
    full = range(len(weights))
    return {S: np.full((n, 4), float(sum(weights[j] for j in S))) for r in range(len(weights) + 1) for S in itertools.combinations(full, r)}


def test_average_uses_the_change_alone_where_the_seasonal_model_abstains():
    out = K.average(np.full((2, 4), 1.), np.full((2, 4), 3.), np.array([True, False]))
    assert out[0].tolist() == [2.] * 4 and out[1].tolist() == [1.] * 4


def test_changes_of_an_additive_forecast_are_the_weights():
    weights = [4., 1., 1., 1., 1.]
    out = K.changes(additive(weights), len(weights))
    for view in ("h1", "path"):
        assert np.allclose(out[view, 1][:, 0], 4.) and np.allclose(out[view, 1][:, 1], 1.)


def test_an_average_with_a_model_of_one_group_raises_the_first_group_ratio():
    v = additive([2., 1., 1., 1., 1.])
    mixed = {S: K.average(x, np.full((5, 4), 2. if 0 in S else 0.), np.ones(5, bool)) for S, x in v.items()}
    before, after = (np.divide(*K.changes(q, 5)["h1", 1].mean(0)) for q in (v, mixed))
    assert np.isclose(before, 2.) and np.isclose(after, 4.)


def test_paired_counts_and_corrects_over_the_rivals():
    own = {c: 4. + c / 10 for c in range(12)}
    tests = K.paired(own, {"a": {c: 2. for c in own}, "b": {c: v * (1.1 if c % 2 else .9) for c, v in own.items()}})
    assert tests[0]["higher"] == 12 and tests[1]["higher"] == 6
    assert tests[0]["wilcoxon_holm"] == 2 * tests[0]["wilcoxon"]


def test_the_baseline_is_what_the_groups_do_not_receive():
    phi = np.full((2, 9, 4), .1)
    change, rest = K.baseline_values(np.full((2, 4), 6.), np.array([5., 4.]), phi)
    assert np.allclose(change, [[1.] * 4, [2.] * 4]) and np.allclose(rest, [[.1] * 4, [1.1] * 4])
