"""The full product's own harness package: declared records, reused reduction, a full-run objective."""

import json

import Unemployment_Forecast_Full_Benchmark as harness
from Unemployment_Forecast_Benchmark import benchmark as pilot_benchmark, verdict as pilot_verdict
from Unemployment_Forecast_Full_Benchmark import benchmark, verdict


def test_full_harness_declares_the_full_records_and_reuses_the_pilot_reduction(tmp_path, monkeypatch):
    report = harness.__benchmark__["report"]
    assert set(report["records"]) >= {f"Results/{e}" for e in benchmark.EXPERIMENTS}
    assert harness.__benchmark__["entry"] == {"module": "Unemployment_Forecast_Full_Benchmark.benchmark",
                                              "function": "run"}
    assert benchmark.EXPERIMENTS == pilot_benchmark.EXPERIMENTS
    record = benchmark.reduce({"e5": dict(experiment="E5", scale="full", gate=True)})
    assert record == pilot_benchmark.reduce({"e5": dict(experiment="E5", scale="full", gate=True)},
                                            claim=benchmark.CLAIM)
    assert "protocol scale" in record["claim"] and "proof of concept" not in record["claim"]
    assert verdict.render is pilot_verdict.render and verdict.conclusions is pilot_verdict.conclusions
    assert "full" in verdict.objective().lower() and "pilot cannot" not in verdict.objective().lower()


def test_full_entry_runs_the_named_steps_and_reduces_them(tmp_path, monkeypatch):
    from Unemployment_Forecast_Full import steps

    monkeypatch.setattr(steps, "RESULTS", tmp_path)
    ran = []

    def compute(name, scale=None, **sources):
        ran.append(name)
        (tmp_path / name).mkdir()
        (tmp_path / name / "summary.json").write_text(json.dumps(dict(experiment=name.upper(), scale="full")))
    monkeypatch.setattr(steps, "compute", compute)
    record = benchmark.run(["e5", "e6"])
    assert ran == ["e5", "e6"] and record["experiments"] == ["e5", "e6"] and record["scale"] == "full"


def test_full_harness_names_every_part_of_the_run_it_drives():
    from Unemployment_Forecast_Full import e5, e6, e7, e8, e9, figures, steps, timing

    assert steps.MODULES == {"e5": e5, "e6": e6, "e7": e7, "e8": e8, "e9": e9}
    assert benchmark.probe is timing.epoch
    assert verdict.draw is figures.draw
