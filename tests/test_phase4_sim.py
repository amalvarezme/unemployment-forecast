"""Development-only checks for the synthetic five-lead extension."""

import json
from unittest.mock import patch

import numpy as np
import pytest

from Unemployment_Forecast import attribution as attr, simulation as sim
from Unemployment_Forecast_Benchmark import phase4_sim as bench


def test_five_leads_and_legacy_games():
    plan = bench.seed_plan(0, development=True)
    plant = sim.Plant("main", plan["calibration"][0][0])
    (_, w, y), origin, order = sim.generate(plant, plan["calibration"][0][1], 4)
    for fn in (attr.game, attr.reference):
        legacy = fn(plant, origin, w, order, {})
        extended = fn(plant, origin, w, order, {}, horizons=bench.LEADS)
        for name in ("phi", "bounds"):
            np.testing.assert_allclose(extended[name][:, :, [0, 2, 4]], legacy[name])
        with pytest.raises(ValueError):
            fn(plant, origin, w, order, {}, horizons=(1, 3, 3))
    g = attr.game(plant, origin, w, order, {}, horizons=bench.LEADS)
    np.testing.assert_allclose(g["prediction"], y[:, [0, 2, 5, 8, 11]], atol=1e-8)
    np.testing.assert_allclose(g["phi"], extended["phi"], atol=1e-8)
    np.testing.assert_allclose(g["phi"][:, 3], 0, atol=1e-8)


def test_isolated_simulation_seeds():
    ids = set()
    for dev in (True, False):
        for b in range(20):
            plan = bench.seed_plan(b, development=dev)
            if not dev:
                assert plan["training"] == 900000 + b*1000
            assert plan["members"] == list(range(plan["training"]+10, plan["training"]+16))
            seeds = {plan["training"], plan["validation"], *plan["members"]}
            for split in ("calibration", "test"):
                seeds.update(s for pair in plan[split] for s in pair)
            assert len(seeds) == 56 and seeds.isdisjoint(ids)
            ids.update(seeds)
    with pytest.raises(ValueError):
        bench.measure(0, steps=1, freeze=lambda _: None)
    old = sim.seeds("main", 0)
    old["members"][0] = 900010
    with patch.object(sim, "seeds", return_value=old), pytest.raises(ValueError, match="collision"):
        bench.seed_plan(0)


def test_recursive_ols_uses_coalition_history():
    # y[j+1] = y[5] + 2*w0 + w1, repeated from predicted history at month 7.
    rng = np.random.default_rng(1)
    x, w = rng.normal(size=(80, 30)), rng.normal(size=(80, 4))
    y = np.repeat((x[:, 5] + 2*w[:, 0] + w[:, 1])[:, None], 12, axis=1)
    y[:, 6:] = 1e8
    beta, rank = bench.ols_fit(x, w, y)
    assert rank == 35
    yhat, phi = bench.ols_game(beta, x, w, {})
    for i, gain in enumerate((1, 1, 1, 2, 2)):
        np.testing.assert_allclose(yhat[:, i], x[:, 5] + gain*(2*w[:, 0]+w[:, 1]))
        np.testing.assert_allclose(phi[:, 0, i], gain*2*w[:, 0])
        np.testing.assert_allclose(phi[:, 1, i], gain*w[:, 1])
        np.testing.assert_allclose(phi[:, 2:, i], 0, atol=1e-10)


def test_mass_order_and_common_eligibility():
    values = np.array([[.1]*9+[.01], [-.2]*10, [.3]*8+[0., 0.],
                       [-.2]*10, [5.]*10, [-.1]*9+[-.01]]).T
    eligible = np.array([True, True, True, True, False, True])
    proposal = bench.propose(values, eligible)
    assert proposal == [(1, -1), (3, -1), (0, 1), (5, -1)]
    counts = bench.score(proposal[:2], eligible, np.array([0., .1, 0., -.01, 5., 0.]))
    assert counts["issued"] == 2 and counts["eligible"] == 5
    assert counts["near_zero"] == counts["opposite"] == 1
    assert bench.score([], eligible, np.zeros(6))["risk"] is None


def test_frozen_split_and_matched_counts():
    calls = []
    original = sim.generate
    plan = bench.seed_plan(0, development=True)

    def watch(plant, seed, size):
        if seed in [s[1] for s in plan["test"]]:
            assert calls and calls[-1]["calibration"]["hybrid"]["n"] == 4
        return original(plant, seed, size)

    def run():
        with patch.object(sim, "generate", side_effect=watch):
            result = bench.measure(0, freeze=calls.append, development=True,
                                   systems=2, origins=2, steps=1, train_size=64, draws=2, chunk=2)
        json.dumps(result, allow_nan=False)
        assert not result["failures"], result["failures"]
        assert len(result["rows"]) == 5
        for row in result["rows"]:
            assert row["methods"]["hybrid"]["paths"] == 12
            assert row["methods"]["single"]["paths"] == 1
            assert row["ph_mae"] == row["methods"]["de"]["mae"]
            assert row["stability_ok"] and row["numerical_ok"]
            assert set(row["ports"]) == {"port1", "port2", "port3"}
        for cell in result["counts"]:
            assert cell["rule"]["issued"] == cell["matched"]["issued"]
        assert len(result["counts"]) == 2*4*5*6
        assert all(entry["unbounded"] == entry["count"] == 2 and entry["score"] is None
                   for entry in result["intervals"] if entry["kind"] == "split" and entry["level"] == .95)
        assert max(result["defects"].values()) < 1e-8
        return [{k: v for k, v in row.items() if "cost" not in k and k != "methods"}
                for row in result["rows"]]

    first_pass = run()
    replay = run()
    assert first_pass == replay
    assert len(calls) == 2 and calls[0] == calls[1]
    assert calls[0]["mask_keys"] and calls[0]["choices"]["pooled"]


def test_freeze_failure_never_opens_test():
    generated = []
    source = sim.generate

    def watch(plant, seed, size):
        generated.append(seed)
        return source(plant, seed, size)

    def fail(_):
        raise ArithmeticError("refused freeze")

    with patch.object(sim, "generate", side_effect=watch):
        result = bench.measure(1, freeze=fail, development=True, uncertainty=False,
                               systems=2, origins=2, steps=1, train_size=64)
    assert not result["rows"] and "refused freeze" in str(result["failures"])
    assert len(generated) == 4


def test_paired_dropout_stream_reuses_plain_batches():
    import torch
    from contextlib import nullcontext

    plan = bench.seed_plan(3, development=True)
    plant = sim.Plant("main")
    train = sim.generate(plant, plan["training"], 68)[0]
    val = sim.generate(plant, plan["validation"], 2)[0]
    seed = plan["members"][0]
    plain, record = sim.fit("main", seed, train, val, steps=2)
    with patch.object(bench.uq, "locked", side_effect=lambda net, keys: nullcontext()):
        other, info = bench._dropout_fit(seed, train, 2)
    assert record["mse"] == info["mse"]
    for p, q in zip(plain.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(p, q)


def test_draw_chunks_and_cost_matched_diagnostics():
    import torch

    plan = bench.seed_plan(4, development=True)
    seed = plan["members"][0]
    torch.manual_seed(seed)
    net = sim.Student("main").eval().requires_grad_(False)
    (x, w, _), _, order = sim.generate(sim.Plant("main"), plan["training"], 3)
    result = dict(seeds=dict(members=[seed]), defects={}, solver_seconds=dict(mc={}))
    paths = [bench._paths(result, [net], x, w, order, "test", 0, 6, c) for c in (2, 6)]
    for name in paths[0]:
        np.testing.assert_allclose(paths[0][name], paths[1][name], rtol=0, atol=1e-8)
    mc = {name: np.repeat(values, 6, axis=0) for name, values in paths[0].items()}
    plain = {name: values[:, :1] for name, values in mc.items()}
    methods = bench.summarize(plain, mc, calibration=False)
    np.testing.assert_allclose(methods["mc6"]["mean"], mc["prediction"][0].mean(0))
    np.testing.assert_allclose(methods["hybrid6"]["mean"], mc["prediction"][:, 0].mean(0))


def test_split_conformal_order_and_no_truth_in_proposals():
    from Unemployment_Forecast_Benchmark import phase4_sim_scores as scores

    y = np.arange(1., 21.)[:, None]
    m = dict(mean=np.zeros_like(y), spread=y, width=y)
    locked = bench.calibrate([dict(y=y, methods={"de": m})])["de"]
    assert locked["radii"] == {"0.8": [17.], "0.95": [20.]}
    assert locked["spread"] == locked["width"] == [10.5]
    # Different proposal budgets at each lead; only a withheld plain fine sign
    # is eligible, even if the dropout member would withhold a different one.
    x = np.ones((6, 4, 4, 5))
    x[0, 0, :, 0] = -1.
    x[0, 1:3, :, 1] = -1.
    fine = np.zeros((4, 4, 5), int)
    fine[3] = 1
    hybrid = np.repeat(x, 3, axis=0)
    hybrid[0:3, :, :, 0] = 1.
    methods = {"de": {"internal": x}, "hybrid": {"internal": hybrid}}
    cells = dict(values=x, fine=fine)
    choices = {"pooled": {"rule": None}, "port1": {"rule": None}}
    for j, size in [(0, 2), (1, 1)]:
        eligible, choices_by_name, proposals = scores._decisions(
            cells, methods, choices, "port1", (slice(None), 0, j))
        assert eligible.sum() == 3
        vote, _, kept = choices_by_name["consensus"]
        assert kept.sum() == size == np.count_nonzero(vote)
        assert min(map(len, proposals.values())) == size
        assert all(i != 3 for values in proposals.values() for i, sign in values)
