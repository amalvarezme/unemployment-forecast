"""Gate, scoring and layout of E21-E25 on synthetic files: no GDP value and no held-out target is read."""
import json

import numpy as np
import pytest

from Unemployment_Forecast import gdp_readings as S
from Unemployment_Forecast import gdp_runs as R
from Unemployment_Forecast import heldout as H

Q = 2026 * 4


def test_nothing_past_the_gate_runs_before_protocol_v16_exists(monkeypatch, tmp_path):
    monkeypatch.setattr(R, "PROTOCOL_FILE", tmp_path / "v16.md")
    for call in (R.download, R.run, S.e21, S.e22, S.e23, S.e24, S.e25, lambda: R.fold_job("gdp", 2023, tmp_path / "x")):
        with pytest.raises(SystemExit, match="V16_GATE"):
            call()
    assert not (tmp_path / "x").exists()


def test_the_gate_names_v16_and_the_results_carry_its_sha256(monkeypatch, tmp_path):
    assert R.PROTOCOL_FILE.name.endswith("-v16.md")
    monkeypatch.setattr(R, "PROTOCOL_FILE", tmp_path / "v16.md")
    assert R.protocol() == dict(protocol="v16.md", protocol_sha256=None)
    (tmp_path / "v16.md").write_text("rules")
    assert R.protocol()["protocol_sha256"] == H.sha256(tmp_path / "v16.md") == R.stamp()["protocol_sha256"]


def test_each_fold_has_one_cutoff():
    assert R.cutoff_of(2012) == R.cutoff_of(2025) == H.WINDOW[1]
    assert R.cutoff_of(2026) == 2026 * 4 + 3                     # 2026 Q1 to Q3 and nothing later


def predictions(folder, hybrid_error, lstnet_error):
    """A fold-2026 run with three economies over Q1 to Q3; COL has no Q3 outcome."""
    folder.mkdir(parents=True)
    rows, comp = [], []
    for i, c in enumerate(("AUT", "BEL", "COL")):
        for k in range(3):
            if c == "COL" and k == 2:
                continue
            origin = Q - 1 + k
            for seed in (801, 802):
                rows.append(dict(fold=2026, model="final", seed=seed, country=c, origin=origin, h=1, y=5.0,
                                 pred=5.0 + hybrid_error * (i + 1)))
                comp.append(dict(fold=2026, model="LSTNet (pooled)", seed=seed, country=c, origin=origin, h=1, y=5.0,
                                 pred=5.0 + lstnet_error * (i + 1)))
    H.write_csv(folder / "predictions.csv", rows)
    H.write_csv(folder / "comparators.csv", comp)


@pytest.fixture
def e21_folders(monkeypatch, tmp_path):
    (tmp_path / "v16.md").write_text("")
    monkeypatch.setattr(R, "PROTOCOL_FILE", tmp_path / "v16.md")
    monkeypatch.setattr(H, "RESULTS", tmp_path)
    predictions(R.run_2026(), 0.1, 0.3)
    predictions(R.run_2026(gdp=False), 0.2, 0.3)
    return tmp_path


def test_e21_scores_the_one_contrast_by_economy_and_reports_each_quarter(e21_folders):
    r = S.e21()
    assert r["n"] == 8 and r["mean"] == pytest.approx(-0.2 * (1 + 2 + 3 + 1 + 2 + 3 + 1 + 2) / 8)
    assert r["upper"] < 0 and r["verdict"] == "supported" and r["protocol_sha256"] == R.protocol()["protocol_sha256"]
    assert [q["economies"] for q in r["quarters"]] == [3, 3, 2]
    assert "COL" in r["quarters"][2]["missing"] and "COL" not in r["quarters"][0]["missing"]
    assert r["quarters"][0]["hybrid_without_gdp"] == pytest.approx(0.4)


def test_e21_is_written_once_and_refuses_other_predictions(e21_folders):
    first = S.e21()
    result = e21_folders / "e21" / "result.json"
    stamp = result.stat().st_mtime_ns
    assert S.e21() == first and result.stat().st_mtime_ns == stamp
    with open(R.run_2026() / "predictions.csv", "a") as fh:
        fh.write("2026,final,803,AUT,8103,1,5.0,5.0\n")
    with pytest.raises(SystemExit, match="E21_ALREADY_SCORED"):
        S.e21()


def test_no_other_2026_reading_runs_before_e21(e21_folders):
    for call in (S.e22, S.e24, S.e25):
        with pytest.raises(SystemExit, match="E21_FIRST"):
            call()


def test_the_development_layout_splits_the_comparators_by_folder(tmp_path):
    fold = tmp_path / "folds" / "2012"
    fold.mkdir(parents=True)
    models = ["LSTNet (pooled)", "pooled ridge", "pooled ridge + country seasonal effects", "local linear, per country",
              "persistence"]
    H.write_csv(fold / "comparators.csv", [dict(model=m, seed=0) for m in models])
    H.write_csv(fold / "factorial.csv", [dict(model="attention + ridge", seed=801)])
    for name in ("rows.csv", "predictions.csv", "shapley.npz", "profiles.npz", "run.json"):
        (fold / name).write_text("x")
    R.layout(fold, tmp_path / "dev", 2012)
    read = lambda f: [line.split(",")[0].strip('"') for line in (tmp_path / "dev" / f / "2012" / "predictions.csv")
                      .read_text().splitlines()[1:]]
    assert read("lstnet") == ["LSTNet (pooled)"] and len(read("seasonal")) == 2 and len(read("rolling")) == 2
    assert (tmp_path / "dev" / "final" / "2012" / "shapley.npz").read_text() == "x"


def test_scores_use_common_cells_and_pair_the_arms():
    cell = lambda p: (p, 5.0)
    by = {"a": {("AUT", Q - 1, 1): cell(5.1), ("BEL", Q - 1, 1): cell(5.3)}, "b": {("AUT", Q - 1, 1): cell(5.5)}}
    table = S.mae_by_horizon(by)
    assert table[1] == dict(cells=1, mae=dict(a=pytest.approx(0.1), b=pytest.approx(0.5)))
    d = S.paired_difference(by, "a", "b", 1, quarters=False)
    assert d["mean"] == pytest.approx(-0.4) and d["economy"] == [pytest.approx(-0.4)] * 2 and "quarter" not in d


def test_the_flow_model_window_is_opened_from_the_caller_and_closed_again(monkeypatch):
    """E25 reads dates through 2026 without editing data.py; the pilot's own cutoff comes back."""
    mods = R.flow_modules()
    data = mods["data"]
    monkeypatch.setattr(data, "load", lambda: ({("AUT", q): (5.0, 0) for q in range(2014 * 4, 2027 * 4)}, {}))
    monkeypatch.setattr(mods["coverage"], "admitted", lambda flows: {("AUT", 2026)})
    before = data.CUTOFF, data.FOLDS
    rows = R.flow_rows(mods)
    assert (data.CUTOFF, data.FOLDS) == before
    targets = {r["origin"] + r["h"] for r in rows}
    assert targets == {2026 * 4, 2026 * 4 + 1, 2026 * 4 + 2} and {r["fold"] for r in rows} == {2026}


def test_every_fit_is_scheduled_and_each_comparator_refit_follows_its_own_fold(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    log = []
    monkeypatch.setattr(R, "fold_job", lambda kind, year: log.append((kind, year)) or "fit")
    monkeypatch.setattr(R, "comparator_refit", lambda year: log.append(("refit", year)) or "refit")
    monkeypatch.setattr(R, "flow", lambda: log.append(("flow", 0)) or "flow")
    with ThreadPoolExecutor(1) as ex:
        R.schedule(ex)
    assert set(log) == set(R.jobs_of()) | {("flow", 0)} | {("refit", y) for y in H.FOLDS}
    assert all(log.index(("gdp", y)) < log.index(("refit", y)) for y in H.FOLDS)
