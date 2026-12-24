"""Shared functions touched for E21-E25: the default behaviour is unchanged, and the tenth group is read."""
import numpy as np
import pytest

from Unemployment_Forecast import attribution as A
from Unemployment_Forecast import channel_shares as C
from Unemployment_Forecast import heldout as H

NINE = [name for name, _, _ in A.GROUP_ROWS]


def shapley_file(path, groups, seed=0):
    rng = np.random.default_rng(seed)
    keys = np.array(["AUT|8091", "COL|8091"])
    y = np.zeros((2, 4))
    y[1, 3] = np.nan
    phi = rng.normal(size=(2, len(groups), 4))
    np.savez(path, keys=keys, groups=np.array(groups), phi=phi, y=y)
    return phi, y


@pytest.fixture
def group_of(monkeypatch):
    monkeypatch.setitem(H.GROUP_OF, "AUT", "Europe")
    monkeypatch.setitem(H.GROUP_OF, "COL", "Pacific Alliance")


@pytest.mark.parametrize("groups", [NINE, NINE + ["GDP growth"]])
def test_attribution_shares_reads_as_many_groups_as_the_file_holds(tmp_path, group_of, groups):
    phi, y = shapley_file(tmp_path / "shapley.npz", groups)
    names, shares = H.attribution_shares([tmp_path / "shapley.npz"])
    total = np.nan_to_num(np.abs(phi) * ~np.isnan(y)[:, None, :]).sum(0)
    assert names == groups and sorted(shares) == ["Europe", "Pacific Alliance", "all"]
    np.testing.assert_allclose(shares["all"], total / total.sum(0, keepdims=True))


def test_development_results_default_to_the_frozen_pipeline(monkeypatch, tmp_path):
    assert H.DEV_RESULTS is None and H.dev_results() == H.PIPELINE / "Results"
    monkeypatch.setattr(H, "DEV_RESULTS", tmp_path)
    assert H.dev_results() == tmp_path


def test_table_rows_are_nine_without_gdp_and_ten_with_it():
    assert A.rows_for(NINE) == A.GROUP_ROWS and len(A.GROUP_ROWS) == 9
    assert A.rows_for(NINE + ["GDP growth"]) == A.GROUP_ROWS + (A.GDP_ROW,)
    assert A.SHORT["GDP growth"] == "GDP growth" and A.SHORT["Break and pandemic flags"] == "Flags"


def test_the_demand_channel_appears_only_with_gdp():
    names, _ = C.channel_totals(NINE, np.ones((9, 1)))
    assert "Aggregate demand" not in names and len(names) == len(C.CHANNELS)
    assert C.channel_order(NINE) == [NINE.index(g) for _, members in C.CHANNELS for g in members]
    names, totals = C.channel_totals(NINE + ["GDP growth"], np.arange(10.0)[:, None])
    assert names[-1] == "Aggregate demand" and totals[-1].tolist() == [9.0]
