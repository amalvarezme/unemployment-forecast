import itertools

import numpy as np

from Unemployment_Forecast.deletion import deletion, shapley_from_values


def additive(weights):
    n = len(weights)
    return {S: np.array([[sum(weights[j] for j in S)]], float) for r in range(n + 1)
            for S in itertools.combinations(range(n), r)}


def test_shapley_of_an_additive_game_returns_its_weights():
    assert np.allclose(shapley_from_values(additive([3., -1., .5]), 3)[:, 0, 0], [3., -1., .5])


def test_removing_the_top_groups_against_every_other_choice():
    v = additive([3., 2., .5])
    top, other = deletion(v, shapley_from_values(v, 3), 1)
    assert np.isclose(top.item(), 3.) and np.isclose(other.item(), (2. + .5) / 2)
    top, other = deletion(v, shapley_from_values(v, 3), 2)
    assert np.isclose(top.item(), 5.) and np.isclose(other.item(), (3.5 + 2.5) / 2)
