"""The readings by economy reproduce the stored panel readings and hold what the paper states."""
import json

import numpy as np
import pytest

from Unemployment_Forecast import by_economy as E


@pytest.fixture(scope="module")
def reading(tmp_path_factory):
    folder, old = tmp_path_factory.mktemp("e32"), E.OUT
    (folder / "attribution").symlink_to(old / "attribution")
    E.OUT = folder
    try:
        return E.report(), json.loads((old / "summary.json").read_text())["attribution"], json.loads((old / "by_economy.json").read_text())
    finally:
        E.OUT = old


def test_panel_ratios_are_those_of_the_stored_attribution(reading):
    out, stored, _ = reading
    for v in E.VIEWS:
        for m in ("LSTNet", "Ridge"):
            for k in (1, 2, 3):
                assert out["offset"][v]["panel"][m][k]["ratio"] == pytest.approx(stored[v][m]["deletion"][str(k)]["ratio"], abs=1e-9)


def test_shares_add_to_one_hundred_and_the_file_is_current(reading):
    out, _, kept = reading
    for v in E.VIEWS:
        assert all(sum(s) == pytest.approx(100) for s in out["shares"][v].values())
        assert kept["ratios"][v] == out["ratios"][v] and kept["shares"][v] == out["shares"][v]


def test_alignment_refuses_a_missing_origin():
    z = dict(country=np.array(["A", "B"]), origin=np.array([1, 2]))
    assert E.aligned(z, [("B", 2), ("A", 1)]).tolist() == [1, 0]
    with pytest.raises(KeyError):
        E.aligned(z, [("C", 1)])
