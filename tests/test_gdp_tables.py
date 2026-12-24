"""E22 and E23 tables: comparators that receive GDP say so, those without it stand beside them, and the wording
and channel shares follow the number of input groups. Everything is read from stored files; no fit."""
import json

import numpy as np
import pytest

from Unemployment_Forecast import attribution as A
from Unemployment_Forecast import gdp_readings as GR
from Unemployment_Forecast import heldout as H
from Unemployment_Forecast import readings as Rd

NINE = [name for name, _, _ in A.GROUP_ROWS]
COMPARATORS = {"Pooled LSTNet": "LSTNet (pooled)",
               "Ridge with country seasonal effects": "pooled ridge + country seasonal effects",
               "Ridge with country effects": "pooled ridge"}


@pytest.mark.parametrize("period", list(GR.PERIODS))
def test_comparators_with_and_without_gdp_are_labelled_and_read_from_the_stored_predictions(period):
    targets = GR.PERIODS[period]
    by = GR.forecasters(targets)
    stored = ([GR.R.run_2026(gdp=False) / "comparators.csv"] if period.startswith("2026")
              else [H.RESULTS / "runs" / str(y) / "comparators.csv" for y in H.FOLDS])
    names = list(by)
    for label, model in COMPARATORS.items():
        assert label not in by
        assert names.index(f"{label} without GDP") == names.index(f"{label} with GDP") + 1
        assert by[f"{label} without GDP"] == GR.cells_of(stored, model, targets)
        assert by[f"{label} with GDP"] != by[f"{label} without GDP"]
    assert all(f"{arm} with GDP" in by and arm not in by for arm in H.FACTORIAL)
    for unchanged in ("Local linear", "SARIMA regression", "Seasonal naive", "Persistence"):
        assert unchanged in by


def test_the_2026_difference_without_gdp_on_both_sides_is_exploratory():
    pairs = GR.without_gdp_pairs(GR.forecasters(GR.QUARTERS))
    assert [(a, b, h) for _, a, b, h, _ in pairs] == [(GR.WITHOUT, "Pooled LSTNet without GDP", h)
                                                      for h in (1, 2, 3, 4)]
    one = pairs[0][4]
    assert one["cells"] == 73 and one["mean"] == pytest.approx(-0.031, abs=5e-4)
    assert one["economy"][0] < 0 < one["economy"][1] and "quarter" not in one


def test_gdp_labels_touch_only_the_table_rows_of_comparators_that_receive_gdp():
    text = ("Pooled LSTNet in prose.\n| Pooled LSTNet h1 | 1 |\n| TR1 Ridge with country effects | 2 |\n"
            "| attention + highway h2 | 3 |\n| Local linear | 4 |\n")
    assert GR.label_gdp(text) == (
        "Pooled LSTNet in prose.\n| Pooled LSTNet with GDP h1 | 1 |\n| TR1 Ridge with country effects with GDP | 2 |\n"
        "| attention + highway with GDP h2 | 3 |\n| Local linear | 4 |\n")


def test_the_side_by_side_tables_label_the_gdp_section_and_keep_the_record_byte_identical(tmp_path):
    for folder, row in (("gdp", "| Pooled LSTNet | 1 |\n"), ("record", "| Pooled LSTNet | 2 |\n")):
        (tmp_path / folder / "tables").mkdir(parents=True)
        (tmp_path / folder / "tables" / "e10.md").write_text(row)
    assert GR.beside(tmp_path / "gdp", tmp_path / "record", tmp_path / "out") == ["e10.md"]
    with_gdp, record = (tmp_path / "out" / "e10.md").read_text().split("## Without GDP growth (on record)\n\n")
    assert "| Pooled LSTNet with GDP | 1 |" in with_gdp and record == "| Pooled LSTNet | 2 |\n"


def test_wording_without_gdp_is_the_recorded_one_byte_for_byte():
    recorded = json.loads((H.RESULTS / "e17" / "summary.json").read_text())["readings"]
    assert json.dumps(A.readings_for(NINE)) == json.dumps(A.READINGS) == json.dumps(recorded)
    assert A.group_count_error(["a"], NINE).endswith("are not the nine groups of the protocol")


def test_wording_with_gdp_reads_ten_groups_and_eighteen_values():
    text = json.dumps(A.readings_for(NINE + ["GDP growth"]))
    assert "nine" not in text and "16 raw" not in text
    assert text.count("ten groups") == 3 and text.count("18 raw values") == 2
    assert A.group_count_error(["a"], NINE + ["GDP growth"]).endswith("are not the ten groups of the protocol")


def test_the_stored_e17_wording_of_the_gdp_run_reads_ten_groups():
    stored = json.loads((GR.R.gdp_root() / "e17" / "summary.json").read_text())["readings"]
    assert stored == A.readings_for(NINE + ["GDP growth"])


@pytest.mark.parametrize("root,count", [(H.RESULTS, 9), (GR.R.gdp_root(), 10)])
def test_channel_shares_of_each_version_add_to_one_hundred(root, count):
    shares = json.loads((root / "illustrative" / "e14-shares.json").read_text())
    assert len(shares["groups"]) == count
    for renormalised in (False, True):
        names, totals = GR.channel_shares_of(shares, "all", renormalised)
        assert np.allclose(totals.sum(0), 100) and totals.shape[1] == 4
        assert ("Aggregate demand" in names) == (count == 10)
        assert ("Country level and seasonality" in names) == (not renormalised)


def test_the_channel_table_holds_both_versions():
    table = (H.RESULTS / "e23" / "tables" / "e23-channels.md").read_text()
    assert table == GR.channel_table(GR.R.gdp_root(), H.RESULTS)
    assert "Aggregate demand" in table and "without country identity, renormalised" in table
