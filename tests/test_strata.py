"""D strata of v04 "Timing and feasibility": separate strata, a balanced B2 set and an exclusion log."""

from pathlib import Path

import pytest

from fixtures import FIRST, write_source
from test_monthly import toy_series
from Unemployment_Forecast import releases
from Unemployment_Forecast_Full import strata


@pytest.fixture(scope="module")
def short_segment_source(tmp_path_factory):
    """BEL publishes a genuine partial table at 2022 Q3 (segment restarts in 2022 Q4); AUT one at 2025 Q4."""
    path = tmp_path_factory.mktemp("strata") / "cells.csv.gz"
    gaps = {("BEL", FIRST + i): set(c) for i, c in enumerate([("EU",), ("IU",), ("EU", "IU")])}
    gaps[("AUT", 2025 * 4 + 3)] = {"EU"}
    gaps[("BEL", 2022 * 4 + 2)] = {"UI"}
    write_source(path, gaps=gaps)
    return path


def test_strata_are_disjoint_and_counted(short_segment_source):
    clean, partial = releases.load(short_segment_source)
    s = strata.linked(clean, partial, short_segment_source)
    primary, later, natural = (set(s[k]) for k in ("primary", "later", "natural"))
    assert not (primary & later or primary & natural or later & natural)
    assert set(s["b2"]) <= primary
    assert s["counts"] == {k: len(s[k]) for k in ("primary", "b2", "later", "natural", "natural_min_history")}
    # AUT 2025 Q4 is a genuine partial release, so AUT 2026 Q1 is the natural window.
    assert natural == {("AUT", 2026 * 4)}


def test_b2_requires_every_peer_eligible(short_segment_source):
    """A date enters B2 only when every peer has 8 quarters in its current segment (v04 E8)."""
    clean, partial = releases.load(short_segment_source)
    s = strata.linked(clean, partial, short_segment_source)
    dates = sorted({q for _, q in s["b2"]})
    # BEL's segment restarts at 2022 Q4: its windows 2023 Q4 to 2024 Q3 have fewer than eight
    # quarters before the origin, so those dates are dropped for every peer, AUT included.
    short_dates = set(range(2023 * 4 + 3, 2024 * 4 + 3))
    assert dates == sorted({q for _, q in s["primary"]} - short_dates)
    assert not any(q in short_dates for _, q in s["b2"])
    short = [r for r in s["excluded"] if r["stratum"] == "b2"]
    assert short and all("fewer than 8" in r["reason"] for r in short)


def test_excluded_cases_carry_a_reason(short_segment_source):
    clean, partial = releases.load(short_segment_source)
    s = strata.linked(clean, partial, short_segment_source)
    rows = s["excluded"]
    assert all(set(r) >= {"source", "calendar_key", "information_set", "reason", "stratum"} for r in rows)
    assert all(r["source"] == Path(short_segment_source).name and r["reason"] for r in rows)
    reasons = {r["calendar_key"]: r["reason"] for r in rows if r["stratum"] == "linked"}
    assert "outside the frozen 20-country cohort" in reasons["ZZZ 2023-Q1"]
    assert "target table is not complete" in reasons["AUT 2025-Q4"]


def test_monthly_stratum_lists_absent_months(monkeypatch):
    z = toy_series()
    del z[2025 * 12 + 11]
    s = strata.national(z, "toy")
    assert 2025 * 12 + 11 not in s["monthly"] and len(s["monthly"]) == 23
    assert [r["calendar_key"] for r in s["excluded"]] == ["2025-12"] and "absent" in s["excluded"][0]["reason"]
