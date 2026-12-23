"""Input groups read by economic channel, and shares renormalised without country identity."""
import numpy as np
import pytest

from Unemployment_Forecast.channel_shares import CHANNELS, COUNTRY, channel_order, channel_totals, renormalise

GROUPS = ["own unemployment history", "youth and prime-age unemployment", "participation and employment",
          "long-term unemployment share", "education composition", "unemployment by education",
          "labour-market flows", "regime flags (break, COVID)", "country identity"]


def test_renormalised_shares_drop_country_identity_and_add_to_one():
    shares = np.array([[0.2, 0.5], [0.2, 0.5], [0.6, 0.0]])
    kept, out = renormalise(["a", "b", COUNTRY], shares)
    assert kept == ["a", "b"]
    assert out.tolist() == [[0.5, 0.5], [0.5, 0.5]]


def test_renormalise_leaves_a_horizon_without_country_identity_unchanged():
    shares = np.array([[0.25], [0.75], [0.0]])
    assert renormalise(["a", "b", COUNTRY], shares)[1].tolist() == [[0.25], [0.75]]


def test_renormalise_refuses_a_horizon_held_entirely_by_country_identity():
    with pytest.raises(ValueError):
        renormalise(["a", COUNTRY], np.array([[0.0], [1.0]]))


def test_renormalise_refuses_a_table_without_country_identity():
    with pytest.raises(ValueError):
        renormalise(["a", "b"], np.ones((2, 1)) / 2)


def test_every_input_group_belongs_to_exactly_one_channel():
    members = [g for _, groups in CHANNELS for g in groups]
    assert sorted(members) == sorted(GROUPS)


def test_channel_totals_are_sums_of_the_group_shares():
    shares = np.arange(1.0, 10.0)[:, None] / 45
    names, totals = channel_totals(GROUPS, shares)
    assert names == [name for name, _ in CHANNELS]
    by = dict(zip(names, totals[:, 0]))
    assert by["Skill composition"] == pytest.approx((5 + 6) / 45)
    assert totals.sum() == pytest.approx(1.0)


def test_channel_totals_without_country_identity_omit_its_channel():
    kept, out = renormalise(GROUPS, np.full((9, 2), 1 / 9))
    names, totals = channel_totals(kept, out)
    assert "Country level and seasonality" not in names
    assert totals.sum(axis=0) == pytest.approx([1.0, 1.0])


def test_channel_order_places_each_group_beside_its_channel():
    order = channel_order(GROUPS)
    assert [GROUPS[i] for i in order][:3] == GROUPS[:3]
    assert [GROUPS[i] for i in order][3:5] == ["education composition", "unemployment by education"]
    assert GROUPS[order[-1]] == COUNTRY
