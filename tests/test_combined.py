"""The combined PSANH: its gate, and SARIMA masked by input group."""
import numpy as np
import pytest
from test_families import panel

from Unemployment_Forecast import baselines, combined as B, families as F


def test_no_heldout_fold_runs_before_v19_exists(monkeypatch, tmp_path):
    monkeypatch.setattr(B, "PROTOCOL_FILE", tmp_path / "v19.md")
    with pytest.raises(SystemExit, match="V19_GATE"):
        B.fold(2023, tmp_path / "x.npz")
    assert not (tmp_path / "x.npz").exists()
    B.require_protocol(2022)


@pytest.mark.parametrize("broken", [None, 15, 22])
def test_masked_sarima_recovers_the_path_and_adds_up(broken):
    s = F.country_series(panel(broken=broken), "AAA", 30)
    v, path = B.sarima_values(s, 30), F.sarima_path(s, 30)
    np.testing.assert_allclose(v[True, True] + s[30][0][2], path, atol=1e-9)
    # with the equations held fixed the forecast is linear, so the two groups add up exactly
    np.testing.assert_allclose(v[True, True] - v[False, True], v[True, False] - v[False, False], atol=1e-9)
    assert np.abs(v[True, True] - v[False, True]).max() > .1


def test_masked_sarima_abstains_where_sarima_does():
    assert B.sarima_values(F.country_series(panel(broken=27), "AAA", 30), 30) is None


def test_the_trace_changes_no_forecast():
    s = F.country_series(panel(), "AAA", 30)
    np.testing.assert_array_equal(F.sarima_path(s, 30), F.sarima_path(s, 30, trace=[]))
    equations = []
    np.testing.assert_array_equal(baselines.sarima_regression(s, 31, 4, 8), baselines.sarima_regression(s, 31, 4, 8, equations))
    assert [e["keep"] for e in equations] == [[1, 2], [0, 2], [0, 1]]
