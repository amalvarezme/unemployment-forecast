"""E9 at full scale: the national J2 comparisons and family J tested with E8's linked inputs."""

import json

import numpy as np
import pytest

from test_monthly import toy_context, toy_series
from Unemployment_Forecast import monthly
from Unemployment_Forecast_Full import e9

TINY = dict(label="full", stride=3, seeds=(801,), national_seeds=(801, 802), epochs=2, reps=60, per_seed=1)
LINKED = {f"J1-{e}-{k}" for e in ("GRU", "attention") for k in ("violation-vs-free", "MAE-U-vs-free", "MAE-U-vs-post")}
NATIONAL = {"J2-network-violation-vs-free", "J2-network-MAE-U-vs-free", "J2-network-MAE-U-vs-post",
            "J2-network-MAE-U-vs-protected-regression"}


@pytest.fixture
def toy(monkeypatch):
    monkeypatch.setattr(monthly, "series", lambda raw=None: toy_series())
    monkeypatch.setattr(monthly, "quarterly_context", lambda root=None, country="COL": toy_context())


def linked_inputs(path, n=12):
    rng = np.random.default_rng(1)
    comparisons = [dict(comparison=name, hypothesis="J1", experiment="E8", dates=list(range(8092, 8092 + n)),
                        difference=rng.normal(-.01, .01, n).tolist(), boundary=0.0 if "violation" in name else .02,
                        block=4) for name in sorted(LINKED)]
    power = {name: dict(status="implementation-check", power=None, family_size=10) for name in LINKED}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(family="J", size=10, comparisons=comparisons, power=power)))
    return path


def test_family_j_holds_all_ten_comparisons_under_one_holm(tmp_path, toy):
    inputs = linked_inputs(tmp_path / "e8/family-j-inputs.json")
    summary = e9.run(tmp_path / "e9", TINY, linked=inputs, power_trials=4, power_reps=50)
    rows = json.loads((tmp_path / "e9/significance-family-J.json").read_text())
    assert {r["comparison"] for r in rows} == LINKED | NATIONAL and len(rows) == 10
    assert {r["hypothesis"] for r in rows if r["comparison"] in LINKED} == {"J1"}
    assert {r["experiment"] for r in rows if r["comparison"] in NATIONAL} == {"E9"}
    assert all(r["family"] == "J" and r["correction"] == "Holm" and r["verdict"] == "inconclusive" for r in rows)
    doubled = json.loads((tmp_path / "e9/significance-doubled-block.json").read_text())
    assert len(doubled) == 10 and all(r["block"] in (8, 24) for r in doubled)
    # v04 "Sensitivity uses doubled block length": a doubled block that spans the calendar is undefined.
    assert all((r["verdict"] == "undefined" and r["p_value"] is None) == (r["block"] >= r["n"]) for r in doubled)
    assert summary["scale"] == "full" and summary["family_size"] == 10


def test_absent_linked_inputs_are_untestable_with_a_reason(tmp_path, toy):
    e9.run(tmp_path / "e9", TINY, linked=tmp_path / "missing.json", power_trials=4, power_reps=50)
    rows = json.loads((tmp_path / "e9/significance-family-J.json").read_text())
    missing = [r for r in rows if r["comparison"] in LINKED]
    assert len(missing) == 6 and all(r["verdict"] == "untestable" and "E8" in r["reason"] for r in missing)


def test_full_e9_reports_methods_breakdowns_and_illustration(tmp_path, toy):
    inputs = linked_inputs(tmp_path / "e8/family-j-inputs.json")
    summary = e9.run(tmp_path / "e9", TINY, linked=inputs, power_trials=4, power_reps=50)
    table = json.loads((tmp_path / "e9/tables/methods.json").read_text())
    assert {r["method"] for r in table} == {"Prior year", "Regression", "Protected regression", "Free network",
                                            "Reconciled forecast", "Immutable-U forecast", "Training projection"}
    assert all("upper_vs_protected_regression" in r for r in table)
    breakdown = json.loads((tmp_path / "e9/tables/breakdown.json").read_text())
    assert {"monthly", "annual"} <= set(breakdown)
    extra = {r["comparison"] for r in json.loads((tmp_path / "e9/significance-supplementary.json").read_text())}
    assert {"J2-network-MAE-U-vs-best-statistical", "J2-protected-vs-regression"} <= extra
    figure = json.loads((tmp_path / "e9/illustrative/origins.json").read_text())
    assert figure["first_origin"]["history"] and "first_post_break_origin" in figure
    assert figure["first_origin"]["month"] == "2024-01"
    assert figure["first_post_break_origin"] == figure["first_origin"]
    manifest = json.loads((tmp_path / "e9/manifest.json").read_text())
    assert {r["seed"] for r in manifest["runs"]} == {801, 802} and all(r.get("checkpoint") for r in manifest["runs"])
    assert summary["power"] and (tmp_path / "e9/history-e9.json").is_file()


def test_e9_illustrates_the_recorded_neural_triplets_in_seed_order(tmp_path, toy):
    seeds = (814, 807)
    e9.run(tmp_path, dict(TINY, national_seeds=seeds, cap=True), power_trials=2, power_reps=30)
    figure = json.loads((tmp_path / "illustrative/origins.json").read_text())
    example = figure["first_origin"]
    assert example == figure["first_post_break_origin"]
    neural = ("free", "post", "fixed_free", "exact")
    assert set(example["seed_forecasts"]) == {e9.METHODS[k] for k in neural}
    for arm in neural:
        label = e9.METHODS[arm]
        triplets = example["seed_forecasts"][label]
        assert [r["seed"] for r in triplets] == list(seeds)
        for n, row in enumerate(triplets):
            predictions = json.loads((tmp_path / f"runs/predictions/{arm}-{n}.json").read_text())
            observed = next(r for r in predictions if r["id"] == example["month"])
            assert observed["source"] == f"{arm}-seed{row['seed']}"
            assert row["triplet"] == [observed[k] for k in "PEU"]
        np.testing.assert_array_equal(example["forecasts"][label], np.mean([r["triplet"] for r in triplets], 0))


@pytest.mark.parametrize("fail", [False, True])
def test_manifest_measures_the_actual_national_fits_and_keeps_failures(tmp_path, toy, monkeypatch, fail):
    class Clock:
        now = 0

        def perf_counter(self):
            return self.now

    clock = Clock()
    fit = monthly.fit
    calls = []

    def timed_fit(*args, **kwargs):
        calls.append(len(calls) + 1)
        clock.now += calls[-1]
        if fail and len(calls) == 2:
            raise ValueError("injected training failure")
        return fit(*args, **kwargs)

    monkeypatch.setattr(monthly, "fit", timed_fit)
    monkeypatch.setattr(e9.manifest, "time", clock)
    if fail:
        with pytest.raises((RuntimeError, ValueError), match="injected training failure"):
            e9.run(tmp_path, dict(TINY, cap=True), power_trials=2, power_reps=30)
        assert not (tmp_path / "summary.json").exists() and not (tmp_path / "tables/scores.json").exists()
    else:
        e9.run(tmp_path, dict(TINY, cap=True), power_trials=2, power_reps=30)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    runs = manifest["runs"]
    assert [r["seconds"] for r in runs] == calls == ([1, 2] if fail else [1, 2, 3, 4])
    assert manifest["failed_runs"] == int(fail)
    if fail:
        assert runs[-1]["name"] == "national-free-802" and runs[-1]["status"] == "failed"
        assert "injected training failure" in runs[-1]["error"] and "checkpoint" not in runs[-1]
    for run in runs[:-1] if fail else runs:
        assert run["status"] == "ok" and run["parameters"] > 0 and (tmp_path / run["checkpoint"]).is_file()
        rows = json.loads((tmp_path / run["log"]).read_text())
        assert {(r["seed"], "national-" + r["arm"]) for r in rows} == {(run["seed"], run["arm"])}
        assert [r["epoch"] for r in rows if r["selected"]] == [run["selected_epoch"]]


def test_e9_declares_best_control_rule_and_records_channel_losses(tmp_path, toy):
    summary = e9.run(tmp_path, dict(TINY, cap=True), power_trials=2, power_reps=30)
    assert "test-month" in summary["best_statistical_rule"]
    rows = json.loads((tmp_path / "tables/loss-trajectory.json").read_text())
    assert {r["component"] for r in rows} == {"loss", "loss_P", "loss_E", "loss_U"}
    history = json.loads((tmp_path / "history-e9.json").read_text())
    for r in rows:
        logs = [h for h in history if h["model"] == r["arm"] and h["epoch"] == r["epoch"]]
        assert r["validation_mean"] == pytest.approx(np.mean([h["val_" + r["component"]] for h in logs]))


def test_post_break_example_uses_only_eligible_evaluation_forecasts_after_the_latest_break():
    z = toy_series(last=2028)
    z[2027 * 12] = (z[2027 * 12][0], True)  # after the evaluation period
    months = [2021 * 12, 2023 * 12, 2024 * 12]
    result = dict(months=months, forecasts={k: [np.arange(9).reshape(3, 3)] for k in e9.METHODS})
    examples = e9.illustrate(z, result)
    assert examples["first_origin"]["month"] == "2021-01"
    assert examples["first_post_break_origin"]["month"] == "2024-01"
    assert examples["first_post_break_origin"]["forecasts"]["Free network"] == [6, 7, 8]
    # Removing the eligible origin leaves no post-break example; never fall back to earlier dates.
    months.pop()
    assert e9.illustrate(z, result)["first_post_break_origin"] is None
