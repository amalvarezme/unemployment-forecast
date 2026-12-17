"""E5 at full scale: published masks, shortcut controls, signed widths and the Colombian stock problem."""

import json
from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from fixtures import write_source
from test_monthly import toy_series
from Unemployment_Forecast import bottleneck, monthly
from Unemployment_Forecast_Benchmark import fixtures
from Unemployment_Forecast_Full import e5

TINY = dict(label="full", stride=9, seeds=(801,), epochs=2, reps=60, per_seed=1)


def margins(n):
    return [m for m in product(range(n + 1), repeat=3) if sum(m) == n]


def test_stock_range_matches_exhaustive_enumeration():
    """JOINT.md: the analytic stock-only limit against every five-unit table."""
    for r, c in product(margins(5), repeat=2):
        assert e5.stock_range(r, c) == e5.enumerated_range(r, c), (r, c)
    low, high = e5.stock_range((2, 1, 1), (1, 2, 1))
    assert isinstance(low, Fraction) and low <= 0 <= high


def test_endpoint_total_shortcut_misses_the_interior_total():
    interior = fixtures.named()[1]
    args = fixtures.stack([interior])
    _, sharp_high, _ = bottleneck.interval(*args)
    _, high, feasible = e5.endpoint_total(*args)
    assert feasible[0] and high[0] < sharp_high[0] - 1e-6


def test_ratio_first_shortcut_contains_the_sharp_interval():
    cases = [c for c in fixtures.named() if c["name"] not in ("impossible_box",)]
    args = fixtures.stack(cases)
    low, high, feasible = bottleneck.interval(*args)
    r_low, r_high, r_feasible = e5.ratio_first(*args)
    assert (r_feasible == feasible).all()
    assert (r_low[feasible] <= low[feasible] + 1e-7).all() and (r_high[feasible] >= high[feasible] - 1e-7).all()


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    path = tmp_path_factory.mktemp("e5") / "cells.csv.gz"
    write_source(path)
    return path


def test_full_e5_records_published_masks_shortcuts_and_stocks(tmp_path, source, monkeypatch):
    monkeypatch.setattr(monthly, "series", lambda raw=None: toy_series())
    summary = e5.run(tmp_path, TINY, source=source)
    assert summary["scale"] == "full" and summary["experiment"] == "E5"
    published = json.loads((tmp_path / "tables/published.json").read_text())
    every = json.loads((tmp_path / "runs/published-all.json").read_text())
    assert summary["published_cases"] == len(every) and len({r["mask"] for r in published if r["stratum"] == "primary"}) == summary["distinct_masks"]
    assert all(r["residual"] <= 1e-9 for r in every)
    cases = json.loads((tmp_path / "tables/cases.json").read_text())
    assert all("signed_outer_minus_sharp" in r and "endpoint_total_high" in r and "ratio_first_high" in r
               for r in cases)
    assert summary["shared_mass_strict_improvement"] and summary["stock_gate"]
    assert summary["gates"] == {k: summary[k] for k in ("fixture_gate", "published_gate", "stock_gate",
                                                         "shared_mass_strict_improvement", "outer_box_gate")}
    # v04 E5: the sharp interval must "never exceed the independent outer box beyond tolerance".
    assert summary["outer_box_gate"] == (summary["outside_outer_box"] == 0)
    assert (tmp_path / "manifest.json").is_file() and (tmp_path / "tables/exclusions.json").is_file()
