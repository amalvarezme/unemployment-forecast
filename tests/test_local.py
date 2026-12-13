"""End-to-end admission checks without any production draws."""
from pathlib import Path
import json
from unittest.mock import patch
import pytest

from Unemployment_Forecast_Benchmark import runner


def test_strict_limit_and_no_partial_launch(tmp_path):
    with patch.object(runner, 'run_e1', side_effect=AssertionError), \
         patch.object(runner, 'run_e2', side_effect=AssertionError):
        for cost in (25200., 25201., float('nan'), -5.):
            with patch.object(runner, "local_plan", return_value={"upper_seconds": cost}):
                with pytest.raises(ValueError, match="budget"):
                    runner.all_local(tmp_path/"not-created", workers=12)
        assert not (tmp_path/"not-created").exists()


def test_stage_order_and_no_refitting(tmp_path):
    calls = []
    def fake(stage):
        def invoke(out, **kw):
            calls.append((stage, Path(out).name,kw.get("workers")))
            return {"failed_blocks": 0, "failed_fits": 0, "fits": 0}
        return invoke
    with patch.object(runner, "_publish_shared_reports"), patch.object(runner, "run_e1", fake("e1")), patch.object(runner,"run_e2",fake("e2")), \
         patch.object(runner,"run_e3",fake("e3")), patch.object(runner,"local_plan",return_value={"upper_seconds":25000.}):
        assert runner.all_local(tmp_path/"experiment",workers=12)["status"]=="complete"
    assert calls == [("e1","e1",12),("e2","experiment",3),("e3","experiment",1)]


def test_dev_pipeline_rehearses_in_isolation(tmp_path):
    with patch.object(runner, 'run_e1', side_effect=AssertionError):
        status=runner.all_local(tmp_path,workers=2,rehearsal=True)
    assert status["status"]=="complete" and status["scope"]=="rehearsal"
    assert (tmp_path/"e1/illustrative/forecasts.json").is_file()
    assert (tmp_path/"history-e1.json").is_file()
    assert (tmp_path/"history-e2.json").is_file()
    assert len(json.loads((tmp_path/"significance.json").read_text())) == 10
    assert json.loads((tmp_path/"e3/summary.json").read_text())["fits"] == 0
    assert len(json.loads((tmp_path/"e3/significance.json").read_text())) == 10
    assert json.loads((tmp_path/"e1/manifest.json").read_text())["scope"] == "pilot"
    with pytest.raises(ValueError, match="campaign"):
        runner.all_local(tmp_path,workers=12)


def test_assessment_is_explicit_and_uses_only_verified_primary_outputs(tmp_path):
    from Unemployment_Forecast_Benchmark import reporting
    e1=tmp_path/"e1"
    target=e1/"tables/forecasts.json"
    rows=[dict(variant="price_check",track="COL-M",iso="COL",arm=arm,
               origin=f"{2014+k//12}-{1+k%12:02}",lead=h,paired=True,
               mase=(1 if arm=="ph" else 4)+((k+1)**(j+1)%13)*.01)
          for k in range(84) for j,arm in enumerate(("ph","a","b")) for h in (6,9,12)]
    runner.publish(target, rows)
    runner.publish(e1/"summary.json",{"tables":{"forecasts":runner.sha(target)},"scale":"v01-e1"})
    with pytest.raises(ValueError):
        reporting.adjudicate(e1, "accepted","   ")
    result=reporting.adjudicate(e1,"accepted","Synthetic fixture with full ordered support")
    assert result["inference"]["status"]=="estimated"
    assert len(json.loads((e1/"significance.json").read_text()))==2
    with pytest.raises(ValueError):
        reporting.adjudicate(e1,"rejected","Do not change an existing assessment")
    target.write_text("[]")
    with pytest.raises(ValueError,match="changed"):
        reporting.adjudicate(e1,"accepted","Synthetic fixture with full ordered support")
