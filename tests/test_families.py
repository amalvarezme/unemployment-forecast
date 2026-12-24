"""Comparator families on synthetic series: the gate, the four-quarter SARIMA and what each model may read."""
import numpy as np
import pytest

from Unemployment_Forecast import baselines, families as F


def test_no_heldout_fold_runs_before_the_protocol_exists(monkeypatch, tmp_path):
    monkeypatch.setattr(F, "PROTOCOL_FILE", tmp_path / "v18.md")
    with pytest.raises(SystemExit, match="V18_GATE"):
        F.fold(2023, tmp_path / "x")
    assert not (tmp_path / "x").exists()
    F.require_protocol(2022)
    (tmp_path / "v18.md").write_text("rules")
    F.require_protocol(2023)


def panel(n=40, origin=30, broken=None):
    rng = np.random.default_rng(1)
    season = np.array([1., 0., -1., 0.])
    return {("AAA", q): dict(part15=60 + .1 * rng.normal(), emp15=55 + .1 * rng.normal(),
                             une15=8 + season[q % 4] + .1 * rng.normal(), brk=int(q == broken)) for q in range(n)}


def test_sarima_first_step_is_the_stored_regression_and_the_path_has_four_steps():
    s = F.country_series(panel(), "AAA", 30)
    path = F.sarima_path(s, 30)
    assert np.isfinite(path).all()
    assert path[0] == baselines.sarima_regression(s, 31, 4, min_length=8)[2]
    assert max(s) == 30                                    # the caller's series is not extended


def test_sarima_reads_nothing_dated_after_the_origin():
    p, q = panel(), panel()
    for (c, k), r in q.items():
        if k > 30:
            r.update(part15=0., emp15=0., une15=99.)
    np.testing.assert_array_equal(F.sarima_path(F.country_series(p, "AAA", 30), 30),
                                  F.sarima_path(F.country_series(q, "AAA", 30), 30))
    np.testing.assert_array_equal(F.sarima_path(F.country_series(p, "AAA", 40), 30),
                                  F.sarima_path(F.country_series(p, "AAA", 30), 30))


def test_sarima_abstains_without_eight_quarters_since_the_last_break():
    assert np.isnan(F.sarima_path(F.country_series(panel(broken=27), "AAA", 30), 30)).all()
    assert np.isnan(F.sarima_path(F.country_series(panel(), "BBB", 30), 30)).all()
