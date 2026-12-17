"""Full scale (protocol v04) beside the pilot: separate product, real scale labels, national seeds."""

import json
from pathlib import Path

import pytest

from test_monthly import toy_context, toy_series
from Unemployment_Forecast import evaluation, monthly, releases
from Unemployment_Forecast_Benchmark import benchmark, experiments

REPO = Path(__file__).resolve().parents[1]
TINY = dict(stride=9, seeds=(801,), epochs=2, reps=60, per_seed=1)


def test_full_scale_is_the_protocol_scale():
    """v04: stride 1 (every window), linked seeds 801-803, national seeds 801-805, 10000 reps at seed 1732."""
    full = experiments.FULL
    assert full["label"] == "full" and full["stride"] == 1
    assert full["seeds"] == (801, 802, 803) and full["national_seeds"] == (801, 802, 803, 804, 805)
    assert full["reps"] == 10000 == evaluation.REPETITIONS and evaluation.SEED == 1732
    assert full["epochs"] == 24 and experiments.POC["label"] == "pilot"


def test_summaries_carry_the_scale_they_ran_at(tmp_path):
    summary = experiments.e5(tmp_path, dict(TINY, label="full"))
    assert summary["scale"] == "full"
    assert json.loads((tmp_path / "summary.json").read_text())["scale"] == "full"
    assert experiments.e5(tmp_path / "pilot", TINY)["scale"] == "pilot"


def test_national_arm_takes_national_seeds_not_linked_ones(tmp_path, monkeypatch):
    monkeypatch.setattr(monthly, "series", lambda raw=None: toy_series())
    monkeypatch.setattr(monthly, "quarterly_context", lambda root=None, country="COL": toy_context())
    experiments.e9(tmp_path, scale=dict(TINY, cap=True, label="full", national_seeds=(801, 802)))
    logs = json.loads((tmp_path / "tables/logs.json").read_text())
    assert {row["seed"] for row in logs} == {801, 802}


def test_reduced_summary_reports_the_records_scale():
    assert benchmark.reduce({"e5": {"scale": "full", "gate": True}})["scale"] == "full"
    # Records without a label keep the pilot's reading.
    assert benchmark.reduce({"e5": {"gate": True}})["scale"] == "pilot"


@pytest.mark.skipif(not Path(releases.SOURCE).is_file(), reason="frozen workspace extract not present")
def test_pilot_summaries_stay_byte_identical(tmp_path):
    """The POC scale reproduces the committed pilot summaries byte for byte (about 30 s)."""
    pilot = REPO / "Unemployment-Forecast/Results"
    for name in benchmark.EXPERIMENTS:
        getattr(experiments, name)(tmp_path / name)
        assert (tmp_path / name / "summary.json").read_bytes() == (pilot / name / "summary.json").read_bytes(), name


def test_full_product_is_separate_from_the_pilot():
    """Full records land in Unemployment-Forecast-Full; the pilot folder never holds the full holder."""
    from Unemployment_Forecast_Full import __steps__, steps
    assert steps.PRODUCT == REPO / "Unemployment-Forecast-Full"
    assert all(steps.output(n).parent == steps.RESULTS for n in benchmark.EXPERIMENTS)
    assert steps.SCALE is experiments.FULL
    assert {s["module"] for s in __steps__.values()} == {"Unemployment_Forecast_Full.steps"}
    assert all(s["placement"] == "local" for s in __steps__.values())
    assert not (REPO / "Unemployment-Forecast/Experimental_AGREED.md").exists()
    with pytest.raises(ValueError):
        steps.output("e10")


def test_every_full_step_runs_its_own_module_and_e9_reads_e8(tmp_path, monkeypatch):
    import Unemployment_Forecast_Full as full
    from Unemployment_Forecast_Full import steps

    assert full.__steps__["e9"]["reads"] == ["Results/e8"]
    assert all(full.__steps__[n]["reads"] == [] for n in ("e5", "e6", "e7", "e8"))
    monkeypatch.setattr(steps, "RESULTS", tmp_path)
    calls = []
    for name in ("e5", "e6", "e7", "e8", "e9"):
        module = __import__(f"Unemployment_Forecast_Full.{name}", fromlist=["run"])
        monkeypatch.setattr(module, "run", lambda out, scale, name=name, **kw: calls.append((name, out, scale["label"])))
        steps.compute(name)
    assert calls == [(n, tmp_path / n, "full") for n in ("e5", "e6", "e7", "e8", "e9")]
    (tmp_path / "e5").mkdir()
    (tmp_path / "e5/summary.json").write_text(json.dumps(dict(experiment="E5", scale="full", gate=True)))
    assert steps.summary()["claim"].startswith("descriptive: retrospective development lane D")
