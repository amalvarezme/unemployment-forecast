"""The full run's timing entry: one epoch of the named arm, every fitted arm reachable."""

import pytest
import torch

from fixtures import write_source
from test_monthly import toy_context, toy_series
from Unemployment_Forecast import monthly
from Unemployment_Forecast_Full import e8, linked, timing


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
    existing = {"v4-joint", "v4-fixed-anchor", "v3-primary", "v3-fixed-band", "v3-archived-mixture",
                "linked-free", "linked-exact", "linked-fixed_u"}
    new = {"v4-pooled", "v4-static", "v4-erm", "v4-rational", "v4-linear"}
    assert waited == timing.arms() and len(set(waited)) == len(waited) == 28
    assert set(waited) == {f"{kind}-{enc}" for kind in existing | new for enc in ("gru", "attention")} | {
        "national-free", "national-exact"}
    monkeypatch.setenv(timing.ENV, "nope")
    with pytest.raises(ValueError, match="unknown arm"):
        timing.epoch({}, iter)
    for cache in (timing._linked, timing._v3, timing._national):
        cache.cache_clear()


def test_epoch_counts_include_repeated_fits_and_national_budgets():
    full, poc = timing.EPOCH_COUNTS["full"], timing.EPOCH_COUNTS["poc"]
    assert set(full) == set(timing.arms())
    assert full["v4-joint-gru"] == 3 * 3 * 24 and full["v3-primary-attention"] == 2 * 3 * 24
    assert full["v4-linear-gru"] == 3 * 24
    assert full["national-free"] == 5 * 40 and poc["national-exact"] == 3 * 40
    assert sum(full.values()) == (4 + 18 + 10) * 3 * 24 + 2 * 5 * 40
    assert sum(poc.values()) == (2 + 4 + 6) * 3 * 24 + 2 * 3 * 40
    for stage, count in (("poc", 16), ("full", 38)):
        assert timing.SCALES[stage] == dict(arms=count, folds=1, seeds=3, epochs=24)


def test_probe_uses_matched_v3_and_preserves_archived_replay(tmp_path, monkeypatch):
    source = tmp_path / "cells.csv.gz"
    write_source(source)
    calls = []
    for method in ("train", "train_matched"):
        monkeypatch.setattr(timing.baselines, method, lambda *args, method=method, **kw: calls.append(method))
    for config in ("primary", "fixed-band", "archived-mixture"):
        timing.run_arm(f"v3-{config}-gru", source)
    assert calls == ["train_matched", "train_matched", "train"]


def test_probe_uses_masked_accounting_features_and_correct_anchor(tmp_path, monkeypatch):
    source = tmp_path / "cells.csv.gz"
    write_source(source)
    ctx = linked.setup(source)
    expected = [e8.batch(ctx, s) for s in ("train", "val")]
    monkeypatch.setattr(timing.accounting, "fit", lambda *args, **kw: (args, kw))
    monkeypatch.setattr(timing.joint, "fit", lambda *args, **kw: (args, kw))
    args, opts = timing.run_arm("linked-free-gru", source)
    for d, batch in zip(args[:2], expected):
        torch.testing.assert_close(d["x"], batch["matched"]["x"])
        torch.testing.assert_close(d["base"], batch["matched"]["base"])
    assert opts["channels"] is True
    for kind in ("fixed-anchor", "joint", "linear"):
        args, opts = timing.run_arm(f"v4-{kind}-gru", source)
        assert args[3] == ("joint" if kind == "fixed-anchor" else kind)
        assert opts.get("employment", False) == (kind == "fixed-anchor")
        for d, batch in zip(args[:2], expected):
            anchor = batch["matched"]["base"] if kind == "fixed-anchor" else batch["base"]
            torch.testing.assert_close(d["base"], anchor)
