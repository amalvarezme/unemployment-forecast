"""E6 at full scale: frozen and re-encoded predecessor audits, reason codes, strata and JOINT.md witnesses."""

import json

import numpy as np
import pytest
import torch as t

from fixtures import write_source
from Unemployment_Forecast import baselines, bottleneck, joint, releases
from Unemployment_Forecast_Benchmark import experiments, fixtures
from Unemployment_Forecast_Full import e6, linked

TINY = dict(label="full", stride=9, seeds=(801,), epochs=2, reps=60, per_seed=1)


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    path = tmp_path_factory.mktemp("e6") / "cells.csv.gz"
    write_source(path)
    return path


def test_diagnosis_agrees_with_feasibility():
    cases = fixtures.named() + fixtures.generated(9101, 20)
    args = fixtures.stack(cases)
    _, _, feasible = bottleneck.interval(*args)
    codes = bottleneck.diagnose(*args)
    assert (~np.any(list(codes.values()), axis=0) == feasible).all()
    assert codes["row_floor_above_ceiling"][[c["name"] for c in cases].index("impossible_box")]


def test_v3_primary_uses_the_calibrated_box(source):
    clean, partial, keys, band = experiments.panel(source, TINY)
    masks = releases.bank(partial)
    d = baselines.build(clean, partial, keys["test"], masks, "partial", band=band)
    h, _, _ = releases.examples(clean, partial, keys["test"])
    low, high, total = joint.limits(h[:, -1], band)
    open_rows = ~d["missing"].eq(0).numpy()
    m = len(masks)
    assert np.allclose(d["totals"].numpy()[open_rows], np.repeat(total, m, 0)[open_rows])
    fixed = baselines.build(clean, partial, keys["test"], masks, "partial")
    assert not t.equal(fixed["totals"], d["totals"])


def test_jury_witness_narrow_box_separates_gains_and_wide_box_ties():
    w = e6.witnesses()
    assert w["wide_tie"] and w["narrow_separates"] and w["interior_extremum"] and w["identity_zero"]
    assert w["interior_endpoint_only"] == pytest.approx([0.8, 0.8]) and w["interior_range"] == pytest.approx([0.8, 1.0])


def test_full_e6_audits_three_methods_per_stratum(tmp_path, source):
    summary = e6.run(tmp_path, TINY, source=source)
    rows = json.loads((tmp_path / "tables/audit.json").read_text())
    methods = {r["method"] for r in rows}
    assert methods == {"Frozen masked context", "Re-encoded predecessor", "Re-encoded proposed model"}
    assert {r["stratum"] for r in rows} >= {"primary", "later"}
    for r in rows:
        for key in ("compatible", "strict", "reversals", "erasures", "non_nested", "largest_expansion", "reasons"):
            assert key in r, key
    assert summary["scale"] == "full" and summary["proposed_non_nested"] == 0 and summary["witnesses_gate"]
    assert summary["storage_error"] <= 1e-9 and summary["closed_form_vs_direct_pp"] <= 1e-6
    assert (tmp_path / "manifest.json").is_file() and (tmp_path / "history-e6.json").is_file()
    assert any(r["arm"] == "v3-primary" for r in json.loads((tmp_path / "manifest.json").read_text())["runs"])


@pytest.fixture(scope="module")
def e6_run(tmp_path_factory, source):
    out = tmp_path_factory.mktemp("e6-run")
    return out, e6.run(out, TINY, source=source)


def test_gate_counts_inside_retractions(e6_run):
    """v04 E6: "Count any violation of interval nesting, structural-map invariance or either retained strict
    sign within the verified set" -- inside-box retractions of the proposed model are in the gate and the table."""
    out, summary = e6_run
    rows = json.loads((out / "tables/audit.json").read_text())
    report = json.loads((out / "tables/report.json").read_text())
    proposed = [r for r in rows if r["method"] == "Re-encoded proposed model" and r["stratum"] == "primary"]
    assert summary["proposed_inside_retractions"] == sum(r["inside_retractions"] for r in proposed)
    assert all("inside_retractions" in r for r in report if r["method"] == "Re-encoded proposed model")
    assert summary["gates"]["inside_retractions"] == (summary["proposed_inside_retractions"] == 0)
    assert summary["gate"] == all(summary["gates"].values())


def test_closed_form_gate_uses_the_declared_tolerance(e6_run):
    """v04 E6: absolute response and storage discrepancies "at most 1e-9"."""
    _, summary = e6_run
    assert summary["gates"]["closed_form_vs_direct"] == (summary["closed_form_vs_direct_pp"] <= 1e-9)


def test_storage_residual_is_measured_on_the_fitted_networks(e6_run):
    """v04 E6: "Check storage balance including supply, cycle bounds and response bounds" on what was fitted,
    not on seeded random systems."""
    out, summary = e6_run
    rows = [r for r in json.loads((out / "tables/audit.json").read_text())
            if r["method"] == "Re-encoded proposed model"]
    assert rows and all(r["storage_error"] is not None and r["storage_cases"] == r["compatible"] for r in rows)
    assert len({r["storage_error"] for r in rows}) > 1 or len(rows) == 1
    assert summary["storage_error"] == max(r["storage_error"] for r in rows if r["stratum"] == "primary")
    assert "storage_error_seeded_systems" in summary


def test_refinement_audit_runs_the_three_declared_sequences(e6_run):
    """v04 E6: "Compare the initial certificate against each admissible single-cell refinement, a fixed row-major
    sequence, its reverse, and full disclosure.\""""
    out, summary = e6_run
    rows = [r for r in json.loads((out / "tables/audit.json").read_text())
            if r["method"] == "Re-encoded proposed model"]
    for r in rows:
        assert set(r["sequences"]) == {"row-major", "reverse", "full"}
        for counts in r["sequences"].values():
            assert {"cases", "steps", "infeasible_inside", "cycle_non_nested", "non_nested", "lost_signs"} <= set(counts)
        assert r["sequences"]["full"]["steps"] <= r["sequences"]["row-major"]["steps"]
    assert any(r["sequences"]["row-major"]["steps"] > r["sequences"]["row-major"]["cases"] for r in rows)
    assert summary["gates"]["sequences"] == all(
        c["non_nested"] == 0 and c["lost_signs"] == 0 and c["cycle_non_nested"] == 0 and c["infeasible_inside"] == 0
        for r in rows if r["stratum"] == "primary" for c in r["sequences"].values())


def test_sequences_nest_on_a_fitted_network(source):
    """The sequences are counts that can fail: a full disclosure never widens a fitted network's range."""
    ctx = linked.setup(source, TINY)
    train, val, d = linked.v4(ctx, "train"), linked.v4(ctx, "val"), linked.v4(ctx, "primary")
    net, _ = joint.fit(train, val, "gru", "joint", 801, 2)
    counts = e6.sequences(net, d)
    assert counts["full"]["steps"] == counts["full"]["cases"] > 0
    assert all(c["non_nested"] == 0 and c["cycle_non_nested"] == 0 for c in counts.values())


def test_disclosure_plot_keeps_the_selected_cases_own_refinements(source):
    ctx = linked.setup(source, TINY)
    d = linked.v4(ctx, "primary")
    net, _ = joint.fit(linked.v4(ctx, "train"), linked.v4(ctx, "val"), "gru", "joint", 801, 2)
    refined = e6.refinement.refine_batch(d)
    i = int(refined["old"][-1])
    with t.no_grad():
        bounds = t.stack(net(refined), dim=1).numpy()
    case = e6.disclosure(net, d, i, "last eligible")
    np.testing.assert_allclose([r["response"] for r in case["disclosures"]], bounds[refined["old"] == i])
