"""Per-origin rehearsal contracts. Use an isolated toy prefix for CPU fits."""
import json
import os
from unittest.mock import patch

import numpy as np
import pytest
import torch

from Unemployment_Forecast_Benchmark import runner
from Unemployment_Forecast import evaluation


def sample():
    raw = np.random.default_rng(15).normal(size=(20, 3))
    return dict(track="four-Q", iso="COL", origin="2017-Q4", cutoff="2017-Q4",
                start="2013-Q1", raw=raw, z=torch.from_numpy(raw), leads=(2, 3, 4),
                targets=[2., 3., 4.], dates=["2018-Q2", "2018-Q3", "2018-Q4"],
                constant=[False]*3, scale=1., series="example")


def test_resume_and_reject_corruption(tmp_path):
    windows = [sample()]
    with patch.object(runner, "windows", return_value=windows):
        result = runner.run(tmp_path, workers=2, seeds=(0, 1), steps=1)
        assert result["successful_fits"] == 6
        assert result["failed_fits"] == 0
        assert result["inference"]["status"] == "not_estimable"
        scores = json.loads((tmp_path/"tables/forecasts.json").read_text())
        assert len(scores) == 18
        assert all(r["mase"] == r["mae"] for r in scores)
        assert len(list((tmp_path/"runs").glob("*.json"))) == 2
        before = {p:p.read_bytes() for p in tmp_path.rglob("*.json")}
        assert runner.run(tmp_path, workers=1, seeds=(0, 1), steps=1) == result
        assert all(p.read_bytes() == b for p, b in before.items())
        with pytest.raises(ValueError, match="stamp"):
            runner.run(tmp_path, steps=2, seeds=(0, 1))
        f = next((tmp_path/"runs").glob("*.json"))
        obj = json.loads(f.read_text())
        obj["members"]["ph"]["means"][0] += 5
        f.write_text(json.dumps(obj))
        with pytest.raises(ValueError, match="checkpoint"):
            runner.run(tmp_path, seeds=(0, 1), steps=1)


def test_failed_fit_retained(tmp_path):
    with patch.object(runner, "windows", return_value=[sample()]), patch.object(
            runner.forecast, "fit", side_effect=ArithmeticError("unresolved solve")):
        report = runner.run(tmp_path, workers=1, steps=1, seeds=(0,))
        assert report["failed_fits"] == 3 and report["successful_fits"] == 0
        assert report["paired_origins"] == 0
        before = {path: path.read_bytes() for path in tmp_path.rglob("*.json")}
        assert runner.run(tmp_path, workers=1, steps=1, seeds=(0,)) == report
        assert all(p.read_bytes() == content for p, content in before.items())
        assert len(json.loads((tmp_path/"tables/failures.json").read_text())) == 3
        assert not any(r["arm"] == "ph" for r in json.loads((tmp_path/"tables/forecasts.json").read_text()))


def test_lock_and_input_drift(tmp_path):
    import fcntl
    with pytest.raises(ValueError, match="manifest"):
        runner.windows(tmp_path)
    fd = os.open(tmp_path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            runner.run(tmp_path, workers=1)
    finally:
        os.close(fd)


def test_inference_requires_complete_calendar():
    dates = [f"{2014+i//12}-{1+i%12:02}" for i in range(60)]
    losses = np.random.default_rng(2).uniform(0, 1, size=(60,3,3))
    losses[:,1:] += 2
    assert evaluation.block_tests(dates[:47], losses[:47])["status"] == "not_estimable"
    assert evaluation.block_tests(dates, losses, dependence_ok=False)["status"] == "descriptive_only"
    x = evaluation.block_tests(dates, losses, dependence_ok=True)
    assert x["mcs"] == ["ph"] and len(x["contrasts"]) == 2
    assert all(c["p_adjusted"] < .05 and c["ci_high"] < 0 for c in x["contrasts"])
    assert set(x["sensitivity"]) == {"6","18"}
    assert evaluation.block_tests(dates, np.ones_like(losses), dependence_ok=True)["status"] == "not_estimable"
