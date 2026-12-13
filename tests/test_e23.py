import json
from unittest.mock import patch
import pytest

from Unemployment_Forecast_Benchmark import runner
from Unemployment_Forecast import simulation


def test_rehearsal_and_frozen_replay(tmp_path):
    with pytest.raises(ValueError):
        runner.run_e3(tmp_path, rehearsal=True)
    with pytest.raises(ValueError):
        runner.run_e2(tmp_path, representative=True)
    result = runner.run_e2(tmp_path, rehearsal=True)
    assert result["failed_blocks"] == 0 and result["successful_fits"] == 18
    assert result["scope"] == "rehearsal"
    freeze = tmp_path/"e2/frozen/main-00.json"
    assert freeze.is_file()
    with patch.object(simulation, "fit", side_effect=AssertionError):
        assert runner.run_e2(tmp_path, rehearsal=True) == result
        e3 = runner.run_e3(tmp_path, rehearsal=True)
        assert e3["verdict"] == "inconclusive" and e3["fits"] == 0
        assert len(json.loads((tmp_path/"e3/significance.json").read_text())) == 10
        before = freeze.read_text()
        freeze.write_text(before.replace('"pooled"', '"tampered"'))
        assert freeze.read_text() != before
        with pytest.raises(ValueError, match="(checkpoint|freeze|evidence)"):
            runner.run_e3(tmp_path, rehearsal=True)


def test_freeze_before_test_and_failed_primary(tmp_path):
    original = simulation.generate
    plan = simulation.seeds("main", 0, rehearsal=True)

    def watch(plant, seed, size):
        if seed == plan["test"][0][1]:
            snapshot = json.loads((tmp_path/"e2/frozen/main-00.json").read_text())
            assert set(snapshot["ranked_seeds"]) == set(plan["members"])
            raise ArithmeticError("injected oracle failure")
        return original(plant, seed, size)

    with patch.object(simulation, "generate", side_effect=watch):
        report = runner.run_e2(tmp_path, rehearsal=True)
    assert report["failed_blocks"] == 1
    with patch.object(simulation, "fit", side_effect=AssertionError):
        assert runner.run_e2(tmp_path, rehearsal=True) == report
        assert runner.run_e3(tmp_path, rehearsal=True)["verdict"] == "inconclusive"
