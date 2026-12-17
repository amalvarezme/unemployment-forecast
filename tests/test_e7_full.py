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
    assert {r["arm"] for r in manifest["runs"]} == {
        "v4-joint", "v3-primary", "v3-fixed-band", "v3-archived-mixture", *(f"v4-{arm}" for arm in ARMS)}
    assert manifest["predictions"] and all(p.endswith(".npz") for p in manifest["predictions"])


def test_failed_primary_fit_is_explained_but_an_unexplained_absence_gates_the_family(tmp_path, monkeypatch):
    source = tmp_path / "source.csv.gz"
    write_source(source)
    fit = e7.linked.fit_v4

    def fail_gru(run, train, val, encoder, seed, epochs, arm="joint"):
        if encoder == "gru" and arm == "joint":
            def fail():
                raise ValueError("synthetic structural failure")
            return run.fit("v4-joint-gru-801", fail, encoder=encoder, arm="v4-joint", seed=seed)
        return fit(run, train, val, encoder, seed, epochs, arm)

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


ARMS = {"pooled": "Pooled effects", "static": "Static regime", "erm": "No robust term",
        "rational": "Free rational response", "linear": "Linear slope"}


def test_controls_have_distinct_fits_and_descriptive_counts_and_paths(result):
    out, summary = result
    manifest = json.loads((out / "manifest.json").read_text())
    rows = json.loads((out / "tables/counts.json").read_text())
    history = json.loads((out / "history-e7.json").read_text())
    assert not summary["failed_fits"]
    assert len(history) == len({(r["model"], r["seed"], r["epoch"]) for r in history})
    assert len(manifest["predictions"]) == len(set(manifest["predictions"]))
    for encoder in ("gru", "attention"):
        for arm, label in ARMS.items():
            name = f"v4-{arm}-{encoder}-801"
            fit = next(r for r in manifest["runs"] if r["name"] == name)
            assert (out / fit["checkpoint"]).exists()
            log = json.loads((out / fit["log"]).read_text())
            assert len(log) == TINY["epochs"] and all(r in history for r in log)
            assert all(r["model"] == f"v4-{arm}-{encoder}" for r in log)
            if arm == "erm":
                assert all(r["loss_endpoint"] == 0. for r in log)
            for stratum in ("primary", "later", "natural"):
                pred = np.load(out / f"runs/predictions/{name}-{stratum}.npz")
                fixed = np.load(out / f"runs/predictions/fixed-ols-{stratum}.npz")
                np.testing.assert_array_equal(pred["id"], fixed["id"])
                assert pred["source"] == name
            controls = [r for r in rows if r["encoder"] == encoder and r["method"] == label]
            assert {r["stratum"] for r in controls} == set(e7.STRATA)
            assert all(not r["decision"] and r["parameters"] == fit["parameters"] for r in controls)
            primary = next(r for r in controls if r["stratum"] == "primary")
            assert primary["effective_parameters"] < primary["parameters"]
            assert primary["u_mae"] is not None and primary["matched"] is not None
            natural = next(r for r in controls if r["stratum"] == "natural")
            assert natural["direction_scored"] == 0 and natural["direction_accuracy"] is None
        selected = {r["method"]: r for r in rows if r["encoder"] == encoder and r["stratum"] == "primary"}
        assert selected["No structural flow"]["u_mae"] == selected["Observable regression"]["u_mae"]
        assert selected["No structural flow"]["zero_correction_share"] == 1.
        assert selected["No structural flow"]["direction_accuracy"] is None
        assert selected["Proposed"]["effective_parameters"] > selected["Free rational response"]["effective_parameters"]
        assert selected["Free rational response"]["effective_parameters"] > selected["Linear slope"]["effective_parameters"]
        assert selected["Proposed"]["effective_parameters"] > selected["Pooled effects"]["effective_parameters"]


def test_direction_uses_certified_cycle_not_response_or_future_unemployment():
    # Three issued with known cycles (two correct, one realised zero), one unknown and one silent.
    t = e7.t
    d = dict(lo=t.tensor([1., -3., 1., 1., -1.]), hi=t.tensor([2., -2., 2., 2., 1.]),
             truth=t.tensor([1.5, -2.5, 0., np.nan, 1.]), known=t.tensor([True, True, True, False, True]))
    counts = e7.direction_counts(d, np.array([-1., 1., 1., -1., 0.]), range(5))
    assert counts == dict(direction_correct=2, direction_scored=3, direction_unknown=1)


def test_real_and_toy_controls_are_paired_on_the_same_history_across_seeds(tmp_path):
    source = tmp_path / "cells.csv.gz"
    write_source(source)
    scale = dict(TINY, seeds=(801, 802))
    e7.run(tmp_path, scale, source=source, power_trials=2, power_reps=30)
    ctx = e7.linked.setup(source, scale)
    d = e7.linked.v4(ctx, "primary")
    i = e7.linked.first_pair(d)
    full = e7.linked.v4(ctx, "primary", "full")
    j = full["keys"].index(d["keys"][i])
    pairs = json.loads((tmp_path / "illustrative/pairs.json").read_text())
    assert len(pairs) == 4
    for row in pairs:
        first = row["earliest_pair"]
        assert first["target"] == d["y"][i].tolist() and first["anchor"] == d["base"][i].tolist()
        assert first["complete_anchor"] == full["base"][j].tolist()
        assert set(first["forecasts"]) == set(first["complete_forecasts"])
        assert first["complete_forecasts"]["No structural flow"] == first["complete_anchor"]
        expected = e7.releases.history(ctx["clean"], [d["keys"][i]])[0]
        np.testing.assert_allclose([h["rates"] for h in first["history"]], e7.releases.linked_rates(e7.t.tensor(expected)))
        np.testing.assert_array_equal(np.array(first["visible"], dtype=float), d["shown"][i])
        for example in (first, row["witness"]):
            assert {*ARMS.values(), "No structural flow"} <= set(example["forecasts"])
            assert example["forecasts"]["No structural flow"] == example["forecasts"]["Observable OLS"]
        for arm, label in ARMS.items():
            name = f"v4-{arm}-{row['encoder']}-{row['seed']}"
            pred = np.load(tmp_path / f"runs/predictions/{name}-primary.npz")
            assert first["forecasts"][label] == [pred[c][i] for c in "PEU"]
            net = e7.joint.Head(row["encoder"], arm)
            net.load_state_dict(e7.t.load(tmp_path / f"runs/checkpoints/{name}.pt", weights_only=True))
            assert first["complete_forecasts"][label] == e7.score_v4(net.eval(), full)["pred"][j].tolist()
    for encoder in ("gru", "attention"):
        flips = [r["first_reversal_or_erasure"] for r in pairs if r["encoder"] == encoder]
        assert len({(r["country"], r["quarter"], r["mask"]) if r else None for r in flips}) == 1


def test_full_matched_v3_uses_v4_budget_but_archived_and_pilot_keep_adam(tmp_path, monkeypatch):
    source = tmp_path / "cells.csv.gz"
    write_source(source)
    ctx = e7.linked.setup(source, TINY)
    record = e7.manifest.Run("E7", tmp_path, TINY)
    seen = []

    def observe(name, factory):
        def make(*args, **kwargs):
            optimizer = factory(*args, **kwargs)
            seen.append((name, optimizer.defaults["lr"], optimizer.defaults["weight_decay"]))
            return optimizer
        return make

    for name in ("Adam", "AdamW"):
        monkeypatch.setattr(e7.t.optim, name, observe(name, getattr(e7.t.optim, name)))
    for config in ("primary", "fixed-band", "archived-mixture"):
        data = e7.linked.v3(ctx, config, ("val",))
        fit = e7.linked.fit_v3(record, data, "gru", 801, 1, config)
        assert fit is not None
    pilot, chosen = e7.baselines.train(data["train"], data["val"], "gru", "ph", 801, 1)
    for key, weight in pilot.state_dict().items():
        e7.t.testing.assert_close(weight, fit[0].state_dict()[key], atol=0, rtol=0)
    assert seen == [("AdamW", .005, .01)] * 2 + [("Adam", .005, 0.)] * 2
