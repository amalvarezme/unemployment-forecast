"""Invariants of the post hoc data-start reading (Unemployment_Forecast.data_start), synthetic cells only."""
from Unemployment_Forecast import data_start as D


def cells(errors):
    """{(country, origin, h): (forecast, outcome)} with the given absolute error per cell."""
    return {k: (e, 0.0) for k, e in errors.items()}


def test_difference_is_data_minus_zero_on_common_cells():
    data = cells({("AAA", 10, 1): 0.2, ("BBB", 10, 1): 0.4, ("AAA", 11, 1): 0.1, ("CCC", 11, 1): 9.0})
    zero = cells({("AAA", 10, 1): 0.5, ("BBB", 10, 1): 0.4, ("AAA", 11, 1): 0.4})
    r = D.contrast(data, zero, h=1, draws=50)
    assert r["cells"] == 3
    assert round(r["difference"], 6) == -0.2
    assert round(r["mae_data"], 6) == round(0.7 / 3, 6) and round(r["mae_zero"], 6) == round(1.3 / 3, 6)


def test_identical_forecasts_give_zero_intervals_under_both_resamplings():
    data = cells({("AAA", 10, 1): 0.2, ("BBB", 11, 1): 0.4})
    r = D.contrast(data, data, h=1, draws=50)
    assert r["quarter_interval"] == [0.0, 0.0] and r["economy_interval"] == [0.0, 0.0]


def test_horizons_do_not_mix():
    data = cells({("AAA", 10, 1): 1.0, ("AAA", 10, 2): 5.0})
    zero = cells({("AAA", 10, 1): 0.0, ("AAA", 10, 2): 0.0})
    assert D.contrast(data, zero, h=1, draws=20)["difference"] == 1.0


def test_share_of_one_economy_in_the_panel_gain():
    hybrid = cells({("COL", 10, 1): 0.1, ("AAA", 10, 1): 0.3})
    other = cells({("COL", 10, 1): 0.4, ("AAA", 10, 1): 0.4})
    r = D.economy_share(hybrid, other, "COL", h=1)
    assert round(r["difference"], 6) == -0.2
    assert round(r["difference_without"], 6) == -0.1
    assert round(r["share"], 6) == 0.75


def test_table_states_each_horizon_and_the_share():
    rows = [dict(h=1, cells=3, mae_data=0.2, mae_zero=0.4, difference=-0.2, quarter_interval=[-0.3, -0.1], economy_interval=[-0.4, -0.05])]
    md = D.table(rows, dict(economy="COL", difference=-0.2, difference_without=-0.1, share=0.75))
    assert "| 1 | 3 | 0.200 | 0.400 | -0.200 | [-0.300, -0.100] | [-0.400, -0.050] |" in md
    assert "75.0%" in md and "-0.100" in md and "post hoc" in md
