"""Protocol v01 E1 checks, without running any confirmatory fit."""
from collections import Counter
from pathlib import Path
import math

import numpy as np
import pytest

from Unemployment_Forecast import data, evaluation
from Unemployment_Forecast_Benchmark import runner


@pytest.fixture(scope="module")
def schedule():
    if not runner.PANEL.is_dir():
        pytest.skip("requires the locked local panel")
    return runner.schedule(runner.PANEL)


def test_all_eligible_cases(schedule):
    assert Counter(c["variant"] for c in schedule) == {"price_check":206, "lag1":196, "lag2":143}
    assert len({(c["variant"],c["track"],c["iso"],c["origin"]) for c in schedule}) == 545
    assert not any(c["track"] == "six-Q" and c["variant"] == "lag2" for c in schedule)
    assert runner.SEEDS == tuple(range(801,807))
    assert len(schedule)*len(runner.SEEDS)*3 == 9810
    assert len(runner.windows(runner.PANEL)) == 6


def test_cutoff_and_anchors(schedule):
    for c in schedule:
        lag = {"price_check":0, "lag1":1, "lag2":2}[c["variant"]]
        assert data.ordinal(c["cutoff"]) == data.ordinal(c["origin"])-lag
        assert c["periods"] == data.ordinal(c["cutoff"])-data.ordinal(c["start"])+1
        for target, lead, h in zip(c["dates"],c["leads"],c["horizons"],strict=True):
            assert lead == h+lag == data.ordinal(target)-data.ordinal(c["cutoff"])
    monthly = [c for c in schedule if c["track"] == "COL-M"]
    for v in ("price_check","lag1","lag2"):
        rows = [c for c in monthly if c["variant"] == v]
        assert len({(c["start"],c["scale"]) for c in rows}) == 1
        for row in (rows[0],rows[-1]):
            *_, target = data.examples(row["z"], row["leads"])
            assert target[0,2] == row["z"][5+row["leads"][2],0]
    for c in (monthly[0],monthly[-1]):
        x = data.window(runner.PANEL,c["track"],c["iso"],c["origin"])
        if c["variant"] == "price_check":
            np.testing.assert_array_equal(x["raw"],c["raw"])
    assert all(r["targets"] == next(a["targets"] for a in monthly if a["origin"] == r["origin"])
               for r in monthly)


def test_delayed_seasonal_forecast_never_uses_future():
    x = np.arange(60,dtype=float).reshape(20,3)
    refs = evaluation.references({"track":"four-Q", "raw":x, "leads":(4,5,6)})
    assert refs["seasonal"] == x[[19,16,17],0].tolist()


def test_classical_training_only(schedule):
    from Unemployment_Forecast_Benchmark.classical import predict
    subset = [next(c for c in schedule if c["variant"] == "lag2" and c["track"] == t)
              for t in ("COL-M","four-Q")]
    rows = list(predict(subset))
    assert len(rows) == 2
    for result in rows:
        assert set(result) == {"ets","auto_arima"}
        assert all(len(v) == 3 and all(map(math.isfinite,v)) for v in result.values())
    assert rows == list(predict([dict(c,targets=[-100]*3) for c in subset]))


def test_plan_no_training_and_run_restrictions(schedule, monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError("no training during planning")
    monkeypatch.setattr(runner.forecast, "fit", forbidden)
    design = runner.plan(runner.PANEL)
    assert design["fits"] == 9810 and design["units"] == 3270
    assert design["seeds"] == [801,802,803,804,805,806]
    assert design["not_scored"] == {"six-Q/lag2": 7}
    with pytest.raises(ValueError):
        runner.run(tmp_path, seeds=(801,))
    with pytest.raises(ValueError):
        runner.run_e1(runner.OUTPUT, workers=12)


def test_two_delays_have_distinct_checkpoints_and_horizons(schedule, tmp_path, monkeypatch):
    from Unemployment_Forecast_Benchmark import classical
    cases = [next(c for c in schedule if c["track"] == "four-Q" and c["iso"] == "COL"
                  and c["variant"] == v and c["origin"] == "2020-Q4")
             for v in ("price_check", "lag1", "lag2")]
    monkeypatch.setattr(runner,"schedule",lambda p:cases)
    monkeypatch.setattr(runner,"SEEDS",(0,1))
    monkeypatch.setattr(runner,"UPDATES",1)
    result=runner.run_e1(tmp_path,workers=2)
    assert result["successful_fits"] == 18
    assert result["failed_fits"] == 0 and result["h1"] == "inconclusive"
    assert len(list((tmp_path/"runs").glob("*.json"))) == 6
    import json
    rows=json.loads((tmp_path/"tables/forecasts.json").read_text())
    assert len(rows)==72
    assert {r["lead"] for r in rows} == {2,3,4}
    assert {r["variant"] for r in rows} == {"lag1","lag2","price_check"}
    assert {r["arm"] for r in rows} == {"ph","a","b","arx","ets","auto_arima","seasonal","persistence"}
    for h in (2,3,4):
        assert len({r["target_date"] for r in rows if r["lead"]==h})==1
    def forbidden(*args, **kwargs):
        raise AssertionError("completed units must not rerun")
    monkeypatch.setattr(classical,"predict",forbidden)
    monkeypatch.setattr(runner,"measure",forbidden)
    assert runner.run_e1(tmp_path,workers=1)==result


def test_equal_country_weighting_and_matched_dates():
    from Unemployment_Forecast_Benchmark.benchmark import aggregates
    rows = [dict(variant=v,track="four-Q",iso=i,origin=str(j),lead=2,arm="ph",
                 target_date="2020-Q1",nonoverlap_subset=False,paired=True,
                 mase=loss,mae=loss,crps=loss)
            for v,i,j,loss in [("price_check","X",1,10.),("price_check","Y",2,8.),
                               ("price_check","X",2,2.),("lag1","X",2,1.),("lag1","Y",2,1.)]]
    results=aggregates(rows)
    def result(variant,subset):
        return next(r for r in results if r["iso"]=="macro" and r["lead"]=="all"
                    and r["variant"]==variant and r["subset"]==subset)
    assert result("price_check","all")["mase"] == 7.
    assert result("price_check","paired_lag1")["mase"] == 5.
    assert result("lag1","paired_lag1")["mase"] == 1.


def test_inference_excludes_delays():
    from Unemployment_Forecast_Benchmark.benchmark import primary_inference
    rng=np.random.default_rng(0)
    rows=[]
    for k in range(84):
        for arm in ("ph","a","b"):
            for h in (6,9,12):
                rows.append(dict(variant="price_check",track="COL-M",iso="COL",arm=arm,
                                 lead=h,origin=f"{2014+k//12}-{k%12+1:02}",paired=True,
                                 mase=float(rng.random() + (arm!="ph"))))
    other=[dict(row,variant="lag1",mase=0.) for row in rows]
    assert primary_inference(rows)["status"]=="descriptive_only"
    assert primary_inference(rows[:-1], dependence_ok=True)["status"]=="not_estimable"
    assert primary_inference(rows+[rows[0]], dependence_ok=True)["status"]=="not_estimable"
    result=primary_inference(rows+other, dependence_ok=True)
    assert result["status"]=="estimated" and result["n"]==84
    assert result["mcs"]==["ph"] and result["h1"]=="supported"
