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
