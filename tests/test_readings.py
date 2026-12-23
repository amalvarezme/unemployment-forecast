"""Invariants of E18-E20 (Unemployment_Forecast.readings), on small synthetic fixtures only."""
import csv
import json

import pytest

from Unemployment_Forecast import readings as R


def q(year, quarter=1):
    return 4 * year + quarter - 1


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def row(model, seed, c, origin, h, y, pred):
    return dict(model=model, seed=seed, country=c, origin=origin, h=h, y=y, pred=pred)


def test_seed_mean_averages_forecasts_before_scoring(tmp_path):
    f = tmp_path / "p.csv"
    write(f, [row("m", 801, "AAA", 10, 1, 5.0, 4.0), row("m", 802, "AAA", 10, 1, 5.0, 6.0),
              row("m", 801, "BBB", 10, 1, 5.0, ""), row("other", 801, "AAA", 10, 1, 5.0, 9.0)])
    assert R.seed_mean([f], "m") == {("AAA", 10, 1): (5.0, 5.0)}


def test_economy_errors_count_common_cells_and_wins():
    hyb = {("A", 1, 1): (1.0, 0.0), ("A", 2, 1): (1.0, 0.0), ("B", 1, 1): (3.0, 0.0), ("C", 1, 1): (1.0, 0.0)}
    cmp_ = {("A", 1, 1): (2.0, 0.0), ("B", 1, 1): (2.0, 0.0), ("C", 1, 1): (1.0, 0.0), ("C", 9, 1): (9.0, 0.0)}
    out = R.economy_readings({"Hybrid": hyb, "X": cmp_}, 1)
    assert out["A"]["own"]["Hybrid"] == dict(mae=1.0, cells=2)
    assert out["A"]["versus"]["X"] == dict(cells=1, hybrid=1.0, comparator=2.0)
    assert out["C"]["own"]["X"] == dict(mae=5.0, cells=2)
    assert R.count_wins(out, "X") == dict(economies=3, hybrid_lower=1, comparator_lower=1, ties=1)


def test_persons_translation_holds_labour_force_at_its_mean():
    panel = [dict(country="A", quarter=q(2023), lf15=1000.0), dict(country="A", quarter=q(2023, 2), lf15=3000.0),
             dict(country="A", quarter=q(2022, 4), lf15=9e9), dict(country="A", quarter=q(2023, 3), lf15="")]
    lf = R.mean_labour_force(panel, (q(2023), q(2026)))
    assert lf["A"] == dict(thousands=2000.0, quarters=2)
    assert R.persons(0.5, 2000.0) == pytest.approx(10.0)          # 0.5 pp of 2,000 thousand


@pytest.mark.parametrize("target, name", [
    (q(2007, 4), None), (q(2008), "Great Recession"), (q(2009, 4), "Great Recession"), (q(2010), None),
    (q(2011), "Euro-area debt crisis"), (q(2013, 4), "Euro-area debt crisis"), (q(2014), "Calm 2014-2019"),
    (q(2020), "Pandemic"), (q(2021, 4), "Pandemic"), (q(2022), None), (q(2023), "Held-out 2023-2025"),
    (q(2025, 4), "Held-out 2023-2025"), (q(2026), None)])
def test_episode_is_assigned_by_target_quarter(target, name):
    assert R.episode_of(target) == name


def test_episode_uses_origin_plus_horizon():
    cells = {("A", q(2007, 4), 1): (1.0, 0.0), ("A", q(2007, 4), 4): (1.0, 0.0), ("A", q(2007), 1): (1.0, 0.0)}
    assert set(R.in_episode(cells, "Great Recession")) == {("A", q(2007, 4), 1), ("A", q(2007, 4), 4)}


def test_common_cells_are_those_every_forecaster_scores_at_the_horizon():
    a = {("A", 1, 1): (1, 0), ("B", 1, 1): (1, 0), ("A", 1, 4): (1, 0)}
    b = {("A", 1, 1): (1, 0), ("A", 1, 4): (1, 0)}
    assert R.common_cells({"a": a, "b": b}, 1) == [("A", 1, 1)]


def panel_rows(c, year, values):
    return [dict(country=c, quarter=q(year, i + 1), une15=v) for i, v in enumerate(values) if v is not None]


def test_annual_change_needs_all_eight_quarters():
    panel = (panel_rows("A", 2022, [4, 4, 4, 4]) + panel_rows("A", 2023, [5, 5, 6, 6]) +
             panel_rows("B", 2022, [4, 4, None, 4]) + panel_rows("B", 2023, [5, 5, 5, 5]) +
             panel_rows("C", 2022, [4, 4, 4, 4]) + panel_rows("C", 2023, [5, 5, 5, ""]))
    out = R.annual_outcomes(panel, (2023,))
    assert out == {("A", 2023): dict(previous_mean=4.0, change=1.5)}


def test_model_change_is_the_mean_of_four_forecasts_minus_the_previous_year():
    paths = {("A", q(2022, 4)): [5.0, 5.0, 6.0, 8.0], ("B", q(2022, 4)): [5.0, float("nan"), 5.0, 5.0],
             ("A", q(2022, 3)): [0.0] * 4}
    outcomes = {("A", 2023): dict(previous_mean=4.0, change=1.5), ("B", 2023): dict(previous_mean=4.0, change=0.0)}
    assert R.model_changes(paths, outcomes) == {("A", 2023): 2.0}


def test_vintage_parsing_keeps_missing_values_out():
    payload = dict(series=dict(num_found=2, docs=[
        dict(dimensions={"weo-country": "A", "weo-subject": "LUR"}, period=["2022", "2023", "2024"],
             value=[4.0, 5.5, "NA"]),
        dict(dimensions={"weo-country": "MNE", "weo-subject": "LUR"}, period=["2022", "2023"], value=["NA", None])]))
    v = R.parse_vintage(payload)
    assert v == {"A": {2022: 4.0, 2023: 5.5}, "MNE": {}}
    assert R.fund_changes({"2023-04": v}, "04") == {("A", 2023): 1.5}
    assert R.fund_changes({"2023-10": v}, "10") == {}                     # October of 2023 forecasts 2024, "NA"


def test_truncated_vintage_page_is_refused():
    with pytest.raises(SystemExit):
        R.parse_vintage(dict(series=dict(num_found=2000, docs=[])))


def test_annual_scores_use_common_economy_years():
    outcomes = {("A", 2023): dict(change=1.0), ("B", 2023): dict(change=0.0)}
    out = R.annual_errors(outcomes, {"m": {("A", 2023): 1.5, ("B", 2023): 1.0}, "fund": {("A", 2023): 0.0}})
    assert out == {"m": {("A", 2023): 0.5}, "fund": {("A", 2023): 1.0}}


def test_a_stored_fold_whose_control_failed_is_never_read(tmp_path, monkeypatch):
    monkeypatch.setattr(R.H, "RESULTS", tmp_path)
    record = dict(folds={"2016": {"Local linear": dict(admitted=False)},
                         "2012": {"Local linear": dict(admitted=True)}})
    assert R.development_file("Local linear", 2012, record).parent.parent.name == "rolling"
    with pytest.raises(SystemExit, match="E19_STORED_FOLD_REFUSED"):
        R.development_file("Local linear", 2016, record)
    write(R.fold_dir(2016) / "comparators.csv", [row("local linear, per country", 0, "A", 1, 1, 1.0, 1.0)])
    assert R.development_file("Local linear", 2016, record) == R.fold_dir(2016) / "comparators.csv"
    with pytest.raises(SystemExit, match="E19_CONTROL_MISSING"):
        R.development_file("Local linear", 2017, record)
