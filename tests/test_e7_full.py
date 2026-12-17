"""E7 at full scale: coverage gates, unmatched/shared metrics, strata, v3 sensitivities, family H records."""

import json

import numpy as np
import pytest

from fixtures import write_source
from Unemployment_Forecast_Full import e7

TINY = dict(label="full", stride=3, seeds=(801,), epochs=2, reps=60, per_seed=1)
H = {"H6-risk-GRU", "H6-risk-attention", "H6-MAE-GRU", "H6-MAE-attention"}


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    path = tmp_path_factory.mktemp("e7")
    source = path / "cells.csv.gz"
    write_source(source)
    out = path / "e7"
    return out, e7.run(out, TINY, source=source, power_trials=4, power_reps=50)


def test_coverage_gates_are_measured_per_encoder_and_seed():
    """v04: 5% matched coverage, nonempty quotas on half the dates, one declaration per full annual block."""
    dates = [8092, 8093, 8094, 8095, 8096]
    ok = e7.coverage(dates, quota={8092: 1, 8093: 1, 8094: 0, 8095: 1, 8096: 1}, eligible=40)
    assert ok["coverage"] == pytest.approx(4 / 40) and ok["passed"]
    thin = e7.coverage(dates, quota={8092: 1, 8093: 0, 8094: 0, 8095: 0, 8096: 0}, eligible=40)
    assert not thin["passed"] and "half" in thin["reason"]
    rare = e7.coverage(dates, quota={8092: 0, 8093: 0, 8094: 0, 8095: 0, 8096: 1}, eligible=4000)
    assert not rare["passed"] and "5%" in rare["reason"] and "annual block 2023" in rare["reason"]


def test_full_e7_writes_family_h_with_every_gate(result):
    out, summary = result
    rows = json.loads((out / "significance.json").read_text())
    assert {r["comparison"] for r in rows} == H
    assert all(r["hypothesis"] == "H6" and r["experiment"] == "E7" and r["correction"] == "Holm" for r in rows)
    # Four power trials are an implementation check, never a power estimate: every verdict stays inconclusive.
    assert all(r["verdict"] == "inconclusive" for r in rows)
    doubled = json.loads((out / "significance-doubled-block.json").read_text())
    assert {r["comparison"] for r in doubled} == {f"{n}-doubled-block" for n in H}
    extra = {r["comparison"] for r in json.loads((out / "significance-supplementary.json").read_text())}
    assert {"H6-risk-GRU-vs-v3-fixed-band", "H6-risk-GRU-vs-v3-archived-mixture", "H6-risk-GRU-frozen-v3-effect",
            "H6-MAE-GRU-vs-rolling-OLS"} <= extra
    assert summary["scale"] == "full" and set(summary["verdicts"]) == H


def test_full_e7_reports_counts_strata_and_parameters(result):
    out, summary = result
    counts = json.loads((out / "tables/counts.json").read_text())
    proposed = next(r for r in counts if r["method"] == "Proposed" and r["encoder"] == "gru" and r["stratum"] == "primary")
    for key in ("matched", "coverage", "reversals", "erasures", "unknown", "unmatched", "shared", "zero_correction_share",
                "out_of_box", "u_mae", "upper", "decision", "parameters"):
        assert key in proposed, key
    assert {r["stratum"] for r in counts} >= {"primary", "later"}
    assert {r["method"] for r in counts} >= {"Predecessor", "Proposed", "Observable regression"}
    power = json.loads((out / "power.json").read_text())["results"]
    assert set(power) == H and all(r["status"] in ("implementation-check", "withheld", "unattainable")
                                   for r in power.values())
    assert (out / "history-e7.json").is_file() and (out / "tables/loss-trajectory.json").is_file()
    manifest = json.loads((out / "manifest.json").read_text())
    assert {r["arm"] for r in manifest["runs"]} == {"v4-joint", "v3-primary", "v3-fixed-band", "v3-archived-mixture"}
    assert manifest["predictions"] and all(p.endswith(".npz") for p in manifest["predictions"])


def test_failed_primary_fit_is_explained_but_an_unexplained_absence_gates_the_family(tmp_path, monkeypatch):
    source = tmp_path / "source.csv.gz"
    write_source(source)
    fit = e7.linked.fit_v4

    def fail_gru(run, train, val, encoder, seed, epochs):
        if encoder == "gru":
            def fail():
                raise ValueError("synthetic structural failure")
            return run.fit("v4-joint-gru-801", fail, encoder=encoder, arm="v4-joint", seed=seed)
        return fit(run, train, val, encoder, seed, epochs)

    monkeypatch.setattr(e7.linked, "fit_v4", fail_gru)
    monkeypatch.setattr(e7, "_mae_spec", lambda *args: None)
    e7.run(tmp_path, TINY, source=source, power_trials=2, power_reps=30)
    rows = {r["comparison"]: r for r in json.loads((tmp_path / "significance.json").read_text())}
    for name in ("H6-risk-GRU", "H6-MAE-GRU"):
        assert "synthetic structural failure" in rows[name]["reason"]
    assert rows["H6-risk-attention"]["verdict"] == "inconclusive"
    assert "unexplained missing comparison(s): H6-MAE-attention" in rows["H6-risk-attention"]["reason"]


def test_sensitivity_replay_shares_anchors_and_drops_only_duplicate_templates(result):
    ctx = e7.linked.setup(result[0].parent / "cells.csv.gz", TINY)
    masks = ctx["masks"][[0, 0, 1]]
    assert e7.linked.distinct_rows(masks, [("AUT", 8092)] * 3 + [("BEL", 8092)] * 3) == [0, 2, 3, 5]
    for name, d, old in e7.linked.sensitivity_batches(ctx):
        assert d["keys"] == old["keys"]
        np.testing.assert_array_equal(d["shown"], old["visible"].numpy())
        np.testing.assert_array_equal(d["base"].numpy(), old["base"].numpy())
        band = ctx["band"] * (0 if name == "zero-tolerance" else 2)
        np.testing.assert_array_equal(d["box"][2], e7.joint.limits(d["last"], band)[2])


def test_h6_mae_uses_the_training_anchor_on_every_target_even_without_rolling_ols(result, tmp_path, monkeypatch):
    out, summary = result
    source = out.parent / "cells.csv.gz"
    ctx = e7.linked.setup(source, TINY)
    rows = json.loads((out / "tables/counts.json").read_text())
    for r in rows:
        keys = ctx["keys"][r["stratum"]]
        assert r["origins"] == len(keys)
        assert r["dates"] == sorted({q for _, q in keys})
        assert r["decisions"] == len(keys) * (1 if r["stratum"] == "natural" else len(ctx["masks"]))
    assert summary["ols_windows"] == len(ctx["keys"]["primary"]) and summary["ols_absent"] == 0
    d = e7.linked.v4(ctx, "primary")
    new = np.load(out / "runs/predictions/v4-gru-801-primary.npz")
    baseline = np.load(out / "runs/predictions/fixed-ols-primary.npz")
    np.testing.assert_array_equal(baseline["U"], d["base"][:, 2].numpy())
    assert np.any(new["U"] == baseline["U"])  # abstentions still contribute
    diff = np.abs(new["error_U"]) - np.abs(baseline["error_U"])
    dates, scores = e7.evaluation.aggregate(*zip(*[(q, c, 801, i, diff[i]) for i, (c, q) in enumerate(d["keys"])]))
    primary = json.loads((out / "significance.json").read_text())
    row = next(r for r in primary if r["comparison"] == "H6-MAE-GRU")
    assert row["n"] == len(dates) and row["effect_size"] == pytest.approx(scores.mean())
    assert "training-only" in row["effect_size_name"]
    assert not any("anchor-only" in r["comparison"] for r in
                   json.loads((out / "significance-supplementary.json").read_text()))

    # Only the rolling reference is unavailable; no change to H or power.
    monkeypatch.setattr(e7, "rolling_ols", lambda clean, masked: np.full((len(masked["keys"]), 3), np.nan))
    e7.run(tmp_path, TINY, source=source, power_trials=4, power_reps=50)
    for filename in ("significance.json", "power.json"):
        assert (tmp_path / filename).read_bytes() == (out / filename).read_bytes()
    robustness = json.loads((tmp_path / "tables/rolling-ols.json").read_text())
    assert all(r["origins"] == 0 and r["reason"] for r in robustness)
    assert all(r["absent"] == len(ctx["keys"][r["stratum"]]) for r in robustness)


def test_rolling_ols_sees_only_published_cells_and_the_origin_prefix(result):
    ctx = e7.linked.setup(result[0].parent / "cells.csv.gz", TINY)
    masked = e7.linked.v3(ctx, "primary", ("primary",))["primary"]
    c, q = masked["keys"][0]
    expected = e7.rolling_ols(ctx["clean"], masked)[0]
    assert np.isfinite(expected).all()
    leaked = dict(ctx["clean"])
    for key in list(leaked):
        if key[0] == c and key[1] >= q - 1:
            leaked[key] = np.full((3, 3), 1e6)
    np.testing.assert_array_equal(e7.rolling_ols(leaked, masked)[0], expected)
    # A masked release incompatible with the box must fall back to q-2, not use its visible cells.
    masked["active"][0] = False
    fallback = e7.rolling_ols(ctx["clean"], masked)[0]
    masked["visible"][0] = 1e6
    np.testing.assert_array_equal(e7.rolling_ols(ctx["clean"], masked)[0], fallback)
    assert not np.array_equal(expected, fallback)


def test_primary_ols_and_calibrated_fallback_match_between_encoders_and_versions(result):
    ctx = e7.linked.setup(result[0].parent / "cells.csv.gz", TINY)
    ctx["band"] = np.zeros(3)
    ctx["trained"].clear()
    predecessor = e7.linked.v3(ctx, "primary", ("val", "primary", "later", "natural", "dev"))
    ctx["beta"] = predecessor["train"]["beta"]
    for name in ("train", "val", "primary", "later", "natural", "dev"):
        if name in predecessor:
            batch = e7.linked.v4(ctx, name)
            np.testing.assert_array_equal(batch["base"].numpy(), predecessor[name]["base"].numpy())
    assert (~predecessor["primary"]["active"]).any()
