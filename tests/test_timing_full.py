"""The full run's timing entry: one epoch of the named arm, every fitted arm reachable."""

import pytest

from fixtures import write_source
from test_monthly import toy_context, toy_series
from Unemployment_Forecast import monthly
from Unemployment_Forecast_Full import timing


def test_timing_epoch_runs_one_epoch_of_the_named_arm(tmp_path, monkeypatch):
    source = tmp_path / "cells.csv.gz"
    write_source(source)
    monkeypatch.setattr(monthly, "series", lambda raw=None: toy_series())
    monkeypatch.setattr(monthly, "quarterly_context", lambda root=None, country="COL": toy_context())
    monkeypatch.setenv("FULL_TIMING_SOURCE", str(source))
    for cache in (timing._linked, timing._v3, timing._national):
        cache.cache_clear()
    waited = []
    for arm in timing.arms():
        monkeypatch.setenv(timing.ENV, arm)
        timing.epoch({}, lambda items: (waited.append(arm), iter(items))[1])
    assert waited == timing.arms() and len(timing.arms()) == 18
    assert timing.SCALES["full"] == dict(arms=24, folds=1, seeds=3, epochs=24)
    monkeypatch.setenv(timing.ENV, "nope")
    with pytest.raises(ValueError, match="unknown arm"):
        timing.epoch({}, iter)
    for cache in (timing._linked, timing._v3, timing._national):
        cache.cache_clear()
