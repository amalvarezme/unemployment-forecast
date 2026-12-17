"""Inference records in Smith's significance schema, with every v04 verdict rule applied."""

import json

import numpy as np

from Unemployment_Forecast import evaluation
from Unemployment_Forecast_Full import significance

SCHEMA = {"comparison", "test", "statistic", "p_value", "p_adjusted", "correction", "effect_size",
          "effect_size_name", "ci_low", "ci_high", "n", "alpha", "hypothesis", "experiment"}
PASSED = {"status": "passed", "power": 0.95}


def clear_win(n=24, seed=0):
    """Differences far below the margin: supported once every gate holds."""
    return np.random.default_rng(seed).normal(-0.5, 0.05, n)


def inputs():
    return {"J1-GRU-MAE-U-vs-free": dict(difference=clear_win(), boundary=evaluation.MARGIN, block=4),
            "J1-GRU-MAE-U-vs-post": dict(difference=clear_win(seed=1), boundary=evaluation.MARGIN, block=4)}


def test_rows_follow_the_smith_schema():
    rows = significance.primary(inputs(), reps=200, hypothesis="J1", experiment="E8", family="J",
                                power={name: PASSED for name in inputs()})
    assert [r["comparison"] for r in rows] == list(inputs())
    for r in rows:
        assert SCHEMA <= set(r) and r["hypothesis"] == "J1" and r["experiment"] == "E8"
        assert r["correction"] == "Holm" and r["p_adjusted"] >= r["p_value"]
        assert r["blocks"] == 6 and r["undefined_share"] == 0.0 and r["verdict"] == "supported"
        assert r["ci_low"] <= r["statistic"] <= r["ci_high"] and r["n"] == 24


def test_failed_design_power_check_makes_the_verdict_inconclusive():
    power = {"J1-GRU-MAE-U-vs-free": {"status": "failed", "power": 0.41},
             "J1-GRU-MAE-U-vs-post": PASSED}
    rows = {r["comparison"]: r for r in significance.primary(
        inputs(), reps=200, hypothesis="J1", experiment="E8", family="J", power=power)}
    assert rows["J1-GRU-MAE-U-vs-free"]["verdict"] == "inconclusive"
    assert "design-power" in rows["J1-GRU-MAE-U-vs-free"]["reason"]
    assert rows["J1-GRU-MAE-U-vs-post"]["verdict"] == "supported"
    # A check that never ran has not passed.
    unrun = significance.primary(inputs(), reps=200, hypothesis="J1", experiment="E8", family="J")
    assert all(r["verdict"] == "inconclusive" for r in unrun)


def test_unexplained_missing_comparisons_make_the_family_inconclusive():
    expected = [*inputs(), "J1-GRU-violation-vs-free"]
    power = {name: PASSED for name in expected}
    rows = significance.primary(inputs(), reps=200, hypothesis="J1", experiment="E8", family="J",
                                power=power, expected=expected)
    assert all(r["verdict"] == "inconclusive" and "missing comparison" in r["reason"] for r in rows)
    explained = significance.primary(inputs(), reps=200, hypothesis="J1", experiment="E8", family="J",
                                     power=power, expected=expected,
                                     untestable={"J1-GRU-violation-vs-free": "no structural claim issued"})
    by = {r["comparison"]: r for r in explained}
    assert by["J1-GRU-violation-vs-free"]["verdict"] == "untestable"
    assert by["J1-GRU-violation-vs-free"]["reason"] == "no structural claim issued"
    assert by["J1-GRU-MAE-U-vs-free"]["verdict"] == "supported"


def test_too_many_undefined_replicates_are_inconclusive():
    quota = np.array([3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2], dtype=float)
    new = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=float)

    def rate(ix):
        total = quota[ix].sum(-1)
        return np.where(total > 0, new[ix].sum(-1) / np.where(total > 0, total, 1) - 0.5, np.nan)

    rows = significance.primary({"H6-risk-GRU": dict(statistic=rate, n=12, boundary=0.0, block=1)}, reps=500,
                                hypothesis="H6", experiment="E7", family="H",
                                power={"H6-risk-GRU": PASSED})
    assert rows[0]["undefined_share"] > 0.05 and rows[0]["verdict"] == "inconclusive"


def test_doubled_block_sensitivity_is_descriptive_and_bh_adjusted():
    rows = significance.doubled(inputs(), reps=200, hypothesis="J1", experiment="E8")
    assert [r["comparison"] for r in rows] == [f"{n}-doubled-block" for n in inputs()]
    assert all(r["block"] == 8 and r["correction"] == "Benjamini-Hochberg" and r["verdict"] == "descriptive"
               for r in rows)


def test_history_and_loss_trajectory(tmp_path):
    logs = [dict(model="free-gru", seed=s, epoch=e, loss_data=1.0 / e + (s - 801) * 1e-3, val_loss=2.0 / e,
                 selected=e == 2) for s in (801, 802) for e in (1, 2, 3)]
    path = significance.history(tmp_path, "e8", logs)
    assert path.name == "history-e8.json"
    assert len(json.loads(path.read_text())) == 6
    table = significance.loss_trajectory(logs, components=("loss_data",))
    row = next(r for r in table if r["epoch"] == 1)
    assert row["arm"] == "free-gru" and row["component"] == "loss_data"
    assert abs(row["training_mean"] - (1.0 + 0.0005)) < 1e-12 and row["training_sd"] > 0
    assert row["validation_mean"] == 2.0 and row["selected_checkpoint"] == [2, 2]


def test_doubled_block_at_or_beyond_the_calendar_is_undefined_with_its_reason():
    """v04 Inference: "Sensitivity uses doubled block length." A doubled block that covers the whole calendar
    resamples nothing, so the row is undefined with its reason and carries no number."""
    specs = {"J2-network-MAE-U-vs-free": dict(difference=clear_win(), boundary=evaluation.MARGIN, block=12),
             "J1-GRU-MAE-U-vs-free": dict(difference=clear_win(), boundary=evaluation.MARGIN, block=4)}
    rows = {r["comparison"]: r for r in significance.doubled(specs, reps=200, hypothesis="J", experiment="E9")}
    national = rows["J2-network-MAE-U-vs-free-doubled-block"]
    assert national["verdict"] == "undefined" and national["p_value"] is None and national["ci_low"] is None
    assert national["block"] == 24 and national["n"] == 24 and "24" in national["reason"]
    linked = rows["J1-GRU-MAE-U-vs-free-doubled-block"]
    assert linked["block"] == 8 and linked["verdict"] == "descriptive" and linked["p_value"] is not None


def test_structural_selection_mae_is_not_validation_of_loss_or_its_terms():
    logs = [dict(model=name, seed=seed, epoch=1, loss=3., loss_point=1., loss_endpoint=2., val_loss=.7)
            for name in ("v4-gru", "v3-primary-attention", "fixed-anchor-gru") for seed in (801, 802)]
    rows = significance.loss_trajectory(logs, ("loss", "loss_point", "loss_endpoint"))
    assert len(rows) == 9 and all(r["validation_mean"] is None and r["validation_sd"] is None for r in rows)


def test_missing_validation_channel_never_borrows_the_aggregate():
    logs = [dict(model="free-gru", epoch=1, seed=s, loss_data=5., loss_P=4., loss_E=9.,
                 val_loss=3., val_loss_P=p) for s, p in ((801, 2.), (802, 4.))]
    rows = {r["component"]: r for r in significance.loss_trajectory(logs, ("loss_data", "loss_P", "loss_E"))}
    assert rows["loss_data"]["validation_mean"] == 3.
    assert rows["loss_P"]["validation_sd"] == np.std([2., 4.], ddof=1)
    assert rows["loss_E"]["validation_mean"] is None and rows["loss_E"]["validation_sd"] is None
