"""E8 at full scale: control ladder, four neural variants, fixed-anchor sensitivity and family J inputs."""

import json

import numpy as np
import pytest
import torch as t

from fixtures import write_source
from Unemployment_Forecast import accounting, joint
from Unemployment_Forecast_Full import e8, power

TINY = dict(label="full", stride=3, seeds=(801,), epochs=2, reps=60, per_seed=1)


def test_fixed_anchor_sensitivity_adds_the_employment_error():
    err, delta, lo, hi = (t.tensor([.1, -.2]), t.tensor([.05, 0.]), t.tensor([0., -.1]), t.tensor([.1, .1]))
    dev = t.zeros(3, 8)
    p, u0, e = t.tensor([60., 62.]), t.tensor([8., 9.]), t.tensor([55., 56.])
    plain = joint.structural_loss(err, delta, lo, hi, dev, .25)
    full = joint.structural_loss(err, delta, lo, hi, dev, .25, (p, u0, e))
    ee = lambda s: p * (1 - (u0 + s) / 100) - e
    worst = t.maximum((err + lo) ** 2 + ee(lo) ** 2, (err + hi) ** 2 + ee(hi) ** 2)
    expected = (.75 * ((err + delta) ** 2 + ee(delta) ** 2) + .25 * worst).mean()
    assert float(full) == pytest.approx(float(expected)) and float(full) > float(plain)


def test_channel_log_splits_the_triplet_loss_without_changing_the_fit():
    g = t.Generator().manual_seed(3)
    d = dict(x=t.randn(12, 3, 5, generator=g, dtype=t.float64), country=t.zeros(12, dtype=t.long),
             base=t.full((12, 3), 50., dtype=t.float64), y=50 + t.randn(12, 3, generator=g, dtype=t.float64))
    plain, chosen, log = accounting.fit(d, d, "gru", "free", 801, 1, epochs=2)
    split, chosen2, log2 = accounting.fit(d, d, "gru", "free", 801, 1, epochs=2, channels=True)
    assert chosen == chosen2 and all(t.equal(a, b) for a, b in zip(plain.state_dict().values(),
                                                                   split.state_dict().values()))
    assert np.mean([log2[0][f"loss_{c}"] for c in "PEU"]) == pytest.approx(log2[0]["loss_data"])


def test_padded_family_is_never_more_powerful():
    rng = np.random.default_rng(5)
    spec = {"x": dict(kind="mean", differences=rng.normal(-.05, .02, 48), alternative=0.0, boundary=.02)}
    common = dict(seasons=np.arange(48) % 4, planned=24, block=4, period=4, trials=20, reps=200)
    alone = power.family(spec, **common)["x"]["power"]
    padded = power.family(spec, family_size=10, **common)["x"]
    assert padded["power"] <= alone and padded["family_size"] == 10


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    path = tmp_path_factory.mktemp("e8")
    source = path / "cells.csv.gz"
    write_source(source)
    out = path / "e8"
    return out, e8.run(out, TINY, source=source, power_trials=4, power_reps=50)


def test_full_e8_reports_the_ladder_and_every_arm(result):
    out, summary = result
    table = json.loads((out / "tables/arms.json").read_text())
    arms = {r["arm"] for r in table}
    assert {"Free", "Nonlinear post", "Immutable U", "Exact training", "Fixed-U training", "Decoder only",
            "Published v4", "Unclosed v4", "v4 post", "Fixed-anchor training", "Previous same quarter",
            "Observable OLS"} <= arms
    for r in table:
        for key in ("origins", "P_MAE", "E_MAE", "U_MAE", "violation_share", "mean_gap", "max_change"):
            assert key in r
    assert summary["decoder_only_U_equal"]
    assert {r["stratum"] for r in table} >= {"primary", "b2"}


def test_full_e8_hands_family_j_inputs_to_e9(result):
    out, summary = result
    j = json.loads((out / "family-j-inputs.json").read_text())
    names = {c["comparison"] for c in j["comparisons"]}
    assert names == {f"J1-{e}-{k}" for e in ("GRU", "attention")
                     for k in ("violation-vs-free", "MAE-U-vs-free", "MAE-U-vs-post")}
    assert all(c["block"] == 4 and len(c["difference"]) == len(c["dates"]) for c in j["comparisons"])
    assert set(j["power"]) == names and all(p["family_size"] == 10 for p in j["power"].values()
                                            if "family_size" in p)
    extra = {r["comparison"] for r in json.loads((out / "significance-supplementary.json").read_text())}
    assert {"J1-GRU-MAE-U-vs-fixed-U", "J1-GRU-MAE-U-vs-seasonal", "J1-GRU-MAE-U-vs-SARIMA-B2"} <= extra
    assert (out / "history-e8.json").is_file() and (out / "illustrative/window.json").is_file()
    assert summary["family"] == "J" and summary["family_completed_in"] == "E9"


def test_sarima_has_its_balanced_primary_rows_and_all_eligible_later_windows(result):
    rows = json.loads((result[0] / "tables/arms.json").read_text())
    for encoder in ("gru", "attention"):
        arms = {(r["arm"], r["stratum"]): r["origins"] for r in rows if r["encoder"] == encoder}
        assert ("SARIMA regression", "primary") not in arms
        assert arms["SARIMA regression", "b2"] == arms["Free", "b2"] > 0
        # The fixture has one AUT gap in 2024 Q2; the first two 2026 origins lack eight quarters.
        assert arms["SARIMA regression", "later"] == 4
        assert arms["Free", "later"] == 6


def test_matched_arms_start_at_raw_training_only_ols_not_the_published_decoder(result):
    ctx = e8.linked.setup(result[0].parent / "cells.csv.gz", TINY)
    d = e8.batch(ctx, "primary")
    matched = d["matched"]
    old = e8.linked.v3(ctx, "primary", ("primary",))["primary"]
    raw = old["ref"] + old["design"] @ ctx["beta"]
    assert t.equal(matched["base"], raw)
    assert t.equal(d["base"], old["base"])
    assert accounting.gap(raw).max() > 1e-9 and accounting.gap(d["base"]).max() < 1e-9
    assert t.equal(matched["x"], old["x"]) and matched["x"].shape[1] == 4
    assert t.equal(matched["country"], d["country"][d["index"]])
    model = accounting.LinkedHead(matched["x"].shape[-1], "gru", len(joint.IDS))
    with t.no_grad():
        model.head.weight.zero_()
        model.head.bias.zero_()
    values = e8.neural(d, {arm: model for arm in accounting.ARMS})
    free = raw.clamp(0, 100).numpy()
    np.testing.assert_array_equal(values["Free"], free)
    np.testing.assert_allclose(values["Immutable U"], accounting.close(free, free[:, 2]))
    np.testing.assert_allclose(values["Fixed-U training"], values["Immutable U"])
    np.testing.assert_allclose(values["Nonlinear post"], accounting.reconcile(free))
    np.testing.assert_allclose(values["Exact training"], accounting.decoder_only(free))


def test_masked_sarima_and_neural_inputs_ignore_hidden_cells_and_future_targets(result):
    ctx = e8.linked.setup(result[0].parent / "cells.csv.gz", TINY)
    key = country, q = ctx["keys"]["primary"][0]
    ctx["keys"]["primary"] = [key]
    ctx["band"] = np.array([100., 100., .5])
    previous = country, q - 1

    def read():
        data = e8.batch(ctx, "primary")
        values = e8.controls(ctx["clean"], data)["SARIMA regression"]
        return data["matched"]["x"][0], data["matched"]["base"][0], values[0]

    x, base, forecast = read()
    hidden = ctx["masks"][0]
    assert np.isfinite(forecast).all()
    np.testing.assert_array_equal(x[-1, -9:].numpy(), hidden.ravel())
    history = {(c, k): v for (c, k), v in ctx["clean"].items() if c == country and k < q - 1}
    history[previous] = np.where(hidden, ctx["clean"][country, q - 2], ctx["clean"][previous])
    series = e8.experiments._linked_series(history, country)
    np.testing.assert_allclose(10 * x[-1, :3].numpy() + [60, 55, 10], series[q - 1][0])
    np.testing.assert_array_equal(forecast, e8.baselines.sarima_regression(series, q, 4, min_length=8))
    ctx["clean"][previous][hidden] += 3.
    ctx["clean"][key] += 9.
    for actual, expected in zip(read(), (x, base, forecast)):
        np.testing.assert_array_equal(actual, expected)
    ctx["clean"][previous][0, 0] += 1.
    visible_x, _, visible_forecast = read()
    assert not t.equal(visible_x, x) and not np.array_equal(visible_forecast, forecast)
    ctx["clean"][previous][0, 0] += 1e5
    incompatible = read()
    ctx["clean"][previous][1, 1] += 1e5
    for actual, expected in zip(read(), incompatible):
        np.testing.assert_array_equal(actual, expected)
    assert t.equal(incompatible[0][-1, :3], incompatible[0][-2, :3])
    assert t.all(incompatible[0][-1, -9:] == 1.)


def test_e8_examples_include_the_observed_window_target_and_each_control(result):
    out, _ = result
    examples = json.loads((out / "illustrative/window.json").read_text())
    for row in examples:
        assert len(row["history"]) == 4 and all(len(h["rates"]) == 3 for h in row["history"])
        assert set(row["controls"]) == set(e8.CONTROLS)
        assert row["anchor"] == row["controls"]["Observable OLS"]
        assert set(row["variants"]) == set(e8.NEURAL)
        assert len(row["actual"]) == 3 and row["seed"] == 801
        for method in ("Observable OLS", "SARIMA regression"):
            pred = np.load(out / f"runs/predictions/{method.replace(' ', '-')}-primary.npz")
            assert row["controls"][method] == pytest.approx([pred[c][row["row"]] for c in "PEU"])
