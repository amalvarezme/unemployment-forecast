"""Per-epoch loss components of the structural and v3 fits, logged without changing the fit."""

import pytest
import torch as t

from fixtures import write_source
from Unemployment_Forecast import baselines, joint, releases
from Unemployment_Forecast_Benchmark import experiments

TINY = dict(stride=9, seeds=(801,), epochs=3, reps=60, per_seed=1)


@pytest.fixture(scope="module")
def batches(tmp_path_factory):
    path = tmp_path_factory.mktemp("histories") / "cells.csv.gz"
    write_source(path)
    clean, partial, keys, band = experiments.panel(path, TINY)
    masks = releases.bank(partial)
    jt, jv = (joint.data(clean, partial, keys[k], m, band) for k, m in (("train", "fit"), ("val", "partial")))
    bt = baselines.build(clean, partial, keys["train"], masks, "mixed")
    baselines.anchor(bt, bt["y"])
    bt["base"] = baselines.anchor(bt, beta=bt["beta"])
    bv = baselines.build(clean, partial, keys["val"], masks, "partial", beta=bt["beta"])
    return jt, jv, bt, bv


def same(a, b):
    return all(t.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def test_structural_fit_logs_point_endpoint_and_embedding_losses(batches):
    jt, jv, _, _ = batches
    plain, chosen = joint.fit(jt, jv, "gru", "joint", 801, 3)
    log = []
    logged, again = joint.fit(jt, jv, "gru", "joint", 801, 3, log=log)
    assert chosen == again and same(plain, logged)
    assert [r["epoch"] for r in log] == [1, 2, 3] and sum(r["selected"] for r in log) == 1
    assert log[chosen - 1]["selected"]
    for r in log:
        assert abs(r["loss_point"] + r["loss_endpoint"] + r["loss_embedding"] - r["loss"]) < 1e-12
        assert r["val_loss"] >= 0


def test_v3_fit_logs_its_loss_without_changing_the_fit(batches):
    _, _, bt, bv = batches
    plain, chosen = baselines.train(bt, bv, "gru", "ph", 801, 3)
    log = []
    logged, again = baselines.train(bt, bv, "gru", "ph", 801, 3, log=log)
    assert chosen == again and same(plain, logged)
    assert [r["epoch"] for r in log] == [1, 2, 3] and log[chosen - 1]["selected"]
    for r in log:
        assert abs(r["loss_point"] + r["loss_endpoint"] - r["loss"]) < 1e-12
