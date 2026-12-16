"""The proof-of-concept computations run end to end on the synthetic fixtures, at reduced scale."""

import json
import time

import numpy as np
import pytest

from fixtures import write_source
from test_monthly import toy_context, toy_series
from Unemployment_Forecast import monthly
from Unemployment_Forecast_Benchmark import experiments, fixtures

TINY = dict(stride=9, seeds=(801,), epochs=2, reps=60, per_seed=1)


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    path = tmp_path_factory.mktemp("benchmark") / "cells.csv.gz"
    write_source(path)
    return path


def read(out, name="summary.json"):
    return json.loads((out / name).read_text())


def test_e5_agrees_with_the_oracle(tmp_path):
    summary = experiments.e5(tmp_path, TINY)
    assert summary["cases"] == 7 + 3 * 2 and summary["gate"] and summary["false_feasibility"] == 0
    cases, digest = fixtures.e5_cases()
    assert len(cases) == 7 + 3 * 200 and summary["checksum"] == digest
    rows = read(tmp_path, "tables/cases.json")
    assert any(not r["feasible"] for r in rows) and any(r["feasible"] for r in rows)
    assert max(r["residual"] for r in rows) <= 1e-9
    # Empty sign regions are solved programs without an optimum; they do not make a case uncertified.
    assert summary["all_certified"] and any(r["certified"] < r["programs"] for r in rows if r["feasible"])


def test_e6_audit_counts_no_expansion(tmp_path, source):
    summary = experiments.e6(tmp_path, source, TINY)
    assert summary["fits"] == 2 and summary["non_nested"] == 0 and summary["gate"]
    assert summary["closed_form_vs_direct_pp"] <= 1e-6


def test_e7_reports_family_h(tmp_path, source):
    summary = experiments.e7(tmp_path, source, TINY)
    assert set(summary["verdicts"]) == {"H6-risk-GRU", "H6-risk-attention", "H6-MAE-GRU", "H6-MAE-attention"}
    rows = read(tmp_path, "tables/inference.json")
    assert all(r["correction"] == "Holm" and r["adjusted_p"] >= r["raw_p"] for r in rows)


def test_e8_exact_arm_closes_identity(tmp_path, source):
    summary = experiments.e8(tmp_path, source, TINY)
    assert summary["exact_violation_share"] == 0.0 and summary["free_violation_share"] > 0.0
    assert len(read(tmp_path, "tables/inference.json")) == 6


def test_e9_monthly_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(monthly, "series", lambda raw=None: toy_series())
    monkeypatch.setattr(monthly, "quarterly_context", lambda root=None, country="COL": toy_context())
    summary = experiments.e9(tmp_path, scale=dict(TINY, cap=True))
    assert summary["months"] == 24 and set(summary["verdicts"]) == {
        "J2-network-MAE-U-vs-free", "J2-network-MAE-U-vs-post", "J2-protected-vs-regression"}


def test_timing_probe_writes_one_epoch_per_arm(tmp_path, source, monkeypatch):
    from Unemployment_Forecast_Benchmark import timing
    monkeypatch.setattr(monthly, "series", lambda raw=None: toy_series())
    monkeypatch.setattr(monthly, "quarterly_context", lambda root=None, country="COL": toy_context())
    path = tmp_path / "Results/timing.json"
    record = timing.main(path, source=source)
    assert json.loads(path.read_text()) == json.loads(json.dumps(record))
    arms = {m["arm"] for m in record["measurements"]}
    assert arms == {f"{a}-{e}" for e in ("gru", "attention") for a in ("joint", "v3", "free", "exact", "fixed_u")} | {
        "monthly-free", "monthly-exact"}
    assert all(m["unit"] == "epoch" and m["unitsMeasured"] == 1 and m["device"] == "cpu"
               and m["secondsPerUnit"] > 0 for m in record["measurements"])
    assert record["scales"]["poc"]["arms"] == record["scales"]["full"]["arms"] == len(arms)
    assert record["scales"]["full"]["folds"] == 240 and record["scales"]["poc"]["epochs"] == 24


def test_timing_record_matches_estimator_schema_and_excludes_warm_up():
    from Unemployment_Forecast_Benchmark import timing
    seen = []
    slow_first = {"n": 0}

    def arm():
        slow_first["n"] += 1
        seen.append("call")
        if slow_first["n"] == 1:
            time.sleep(0.2)  # one-off warm-up cost that must not be multiplied into the estimate

    records = timing.measure({"arm": arm})
    assert len(seen) == 2
    assert records[0]["secondsPerUnit"] < 0.1
    record = timing.record({"arm": arm})
    assert set(record) == {"schema", "scales", "measurements"}


def test_e7_ols_reference_marks_short_histories_absent(source):
    """A window without 8 uninterrupted quarters before its origin is absent for OLS, never an error."""
    clean, _, keys, _ = experiments.panel(source, TINY)
    country, origin = keys["test"][0]
    short = {k: v for k, v in clean.items() if k[0] != country or k[1] >= origin - 3}
    forecasts = experiments.ols_forecasts(short, keys["test"])
    assert forecasts[country, origin] is None
    assert any(v is not None for k, v in forecasts.items() if k[0] != country)


def test_conclusion_follows_the_measured_numbers():
    from Unemployment_Forecast_Benchmark import benchmark, verdict
    e5 = {"experiment": "E5", "gate": True, "cases": 607, "max_endpoint_discrepancy_pp": 7e-15}
    e8 = {"experiment": "E8", "exact_violation_share": 0.0, "free_violation_share": 1.0,
          "verdicts": {"J1-a": "inconclusive"}}
    reduced = benchmark.reduce({"e5": e5, "e8": e8})
    moved = benchmark.reduce({"e5": dict(e5, cases=12), "e8": dict(e8, free_violation_share=0.4)})
    assert verdict.conclusion(reduced) != verdict.conclusion(moved)
    assert "607" in verdict.conclusion(reduced) and "0.4" in verdict.conclusion(moved)
    # A single experiment summary is concluded from its own numbers too.
    assert verdict.conclusion(e5) != verdict.conclusion(dict(e5, cases=3))
