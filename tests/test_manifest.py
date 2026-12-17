"""The run manifest v04 asks for: versions, split hashes, calendar, masks, seeds, controls, every fit."""

import json

import numpy as np
import pytest
import torch as t

from Unemployment_Forecast_Full import manifest


def test_manifest_records_every_declared_field(tmp_path):
    run = manifest.Run("E8", tmp_path, scale=dict(label="full", seeds=(801, 802)))
    run.splits({"train": [("AUT", 8060), ("BEL", 8060)], "test": [("AUT", 8092)]})
    run.calendar([("AUT", 8092, "complete"), ("AUT", 8097, "genuine partial")])
    run.masks(np.array([[[True, False, False], [False] * 3, [False] * 3]]))
    run.controls(["seasonal", "sarima-regression", "ols"])
    run.abstention("an abstention keeps the anchor-only prediction and stays in the MAE denominator")
    path = run.write()
    record = json.loads(path.read_text())
    for key in ("experiment", "scale", "seeds", "environment", "model_versions", "split_hashes", "release_calendar",
                "ordered_masks", "controls", "abstention", "runs", "inputs"):
        assert key in record, key
    assert record["seeds"] == [801, 802] and record["experiment"] == "E8"
    assert set(record["environment"]) >= {"python", "torch", "numpy", "commit", "sources_sha256", "threads", "device"}
    assert record["model_versions"]["experiments"].endswith("-v04.md")
    assert record["ordered_masks"]["count"] == 1 and len(record["ordered_masks"]["sha256"]) == 64


def test_split_hashes_change_with_the_keys(tmp_path):
    a = manifest.Run("E7", tmp_path, scale={}).splits({"test": [("AUT", 8092)]})
    b = manifest.Run("E7", tmp_path, scale={}).splits({"test": [("AUT", 8093)]})
    assert a["test"]["sha256"] != b["test"]["sha256"] and a["test"]["count"] == 1


def test_failed_runs_are_kept_with_their_error(tmp_path):
    run = manifest.Run("E8", tmp_path, scale={})

    def broken():
        raise ValueError("Invalid validation forecast")

    assert run.fit("free-gru-801", broken, encoder="gru", arm="free", seed=801) is None
    entry = run.record["runs"][0]
    assert entry["status"] == "failed" and "Invalid validation forecast" in entry["error"]
    assert entry["seconds"] >= 0 and entry["peak_rss_mb"] > 0


def test_fit_records_parameters_convergence_checkpoint_and_log(tmp_path):
    run = manifest.Run("E8", tmp_path, scale={})
    net = t.nn.Linear(3, 2)
    log = [dict(epoch=e, loss=1.0 / e, val_loss=2.0 / e, selected=e == 3) for e in (1, 2, 3)]
    result = run.fit("free-gru-801", lambda: (net, 3, log), encoder="gru", arm="free", seed=801,
                     model=lambda r: r[0], selected=lambda r: r[1], log=lambda r: r[2])
    assert result[0] is net
    entry = run.record["runs"][0]
    assert entry["status"] == "ok" and entry["parameters"] == 3 * 2 + 2
    assert entry["selected_epoch"] == 3 and entry["epochs"] == 3 and entry["improving_at_last_epoch"]
    saved = t.load(tmp_path / entry["checkpoint"])
    assert t.equal(saved["weight"], net.weight)
    assert len(json.loads((tmp_path / entry["log"]).read_text())) == 3


def test_predictions_are_unrounded_and_traceable(tmp_path):
    run = manifest.Run("E9", tmp_path, scale={})
    value = 10.123456789012345
    path = run.predictions("free-seed801", ["2024-01"], np.array([[61.0, 55.0, value]]),
                           target=np.array([[61.5, 55.2, 10.0]]), source="free-seed801")
    rows = json.loads((tmp_path / path).read_text())
    assert rows[0]["U"] == value and rows[0]["id"] == "2024-01" and rows[0]["source"] == "free-seed801"
    assert rows[0]["error_U"] == pytest.approx(value - 10.0)


def test_linked_predictions_can_be_written_as_npz(tmp_path):
    run = manifest.Run("E7", tmp_path, scale={})
    value = 7.123456789012345
    path = run.predictions("v4-gru-801", [("AUT", 8092)], np.array([[60.0, 55.0, value]]),
                           target=np.array([[60.0, 55.0, 7.0]]), fmt="npz")
    data = np.load(tmp_path / path)
    assert data["U"][0] == value and str(data["id"][0]) == "AUT 8092" and data["error_U"][0] == pytest.approx(value - 7)


def test_process_memory_and_cross_step_checkpoint_identity(tmp_path):
    net = t.nn.Linear(3, 2)
    for step in ("e6", "e7"):
        run = manifest.Run(step.upper(), tmp_path / step, scale={})
        run.fit("v4-joint-gru-801", lambda: net, model=lambda x: x, arm="v4-joint")
        record = json.loads(run.write().read_text())
        assert record["memory_scope"] == "process high-water mark through each observation"
    assert record["shared_checkpoints"]["e6"]["v4-joint-gru-801"] == record["runs"][0]["checkpoint_sha256"]
    run = manifest.Run("E8", tmp_path / "e8", scale={})
    run.fit("v4-joint-gru-801", lambda: t.nn.Linear(3, 2), model=lambda x: x, arm="v4-joint")
    with pytest.raises(ValueError, match="v4-joint-gru-801"):
        run.write()
