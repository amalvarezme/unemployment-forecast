"""Fresh synthetic checks. No production draw or previous pilot result is loaded."""
import numpy as np
import pytest
import torch

from Unemployment_Forecast import simulation as sim, attribution as attr


def test_disjoint_draws_and_paired_stress():
    seen = set()
    for b in range(20):
        main, rotated, linear = [sim.seeds(arm, b) for arm in sim.ARMS]
        assert main["training"] == 60000+1000*b
        assert rotated == linear and rotated["training"] == main["training"]+500
        for plan in (main, rotated):
            ids = [plan["training"], plan["validation"], *plan["members"]]
            for tag in ("calibration", "test"):
                ids.extend(seed for pair in plan[tag] for seed in pair)
            assert len(set(ids)) == 56 and seen.isdisjoint(ids)
            seen.update(ids)
    assert sim.seeds("main", 0, rehearsal=True)["training"] not in seen
    source = sim.Plant("main", 90001)
    stress = sim.Plant("rotate", 90001)
    u, v = source.ports[1]
    np.testing.assert_allclose(stress.ports[1], [v, -u])


@pytest.mark.parametrize("arm", ["main", "rotate", "linear"])
def test_oracle_and_permutations(arm):
    plant = sim.Plant(arm, 90002)
    (history, w, y), origin, order = sim.generate(plant, 90003, 4)
    assert history.shape == (4, 30)
    assert np.any(order != np.arange(4))
    defects = {}
    game = attr.game(plant, origin, w, order, defects)
    ref = attr.reference(plant, origin, w, order, defects)
    np.testing.assert_allclose(ref["phi"], game["phi"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(ref["bounds"], game["bounds"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(game["prediction"], y[:, [0,5,11]], rtol=0, atol=1e-8)
    np.testing.assert_allclose(game["phi"][:, 3], 0., atol=1e-8)
    np.testing.assert_allclose(game["power"][:, 3], 0., atol=1e-8)
    np.testing.assert_allclose(game["deletion"][:, 3], 0., atol=1e-8)
    assert max(defects.values()) < 1e-8
    with pytest.raises(ArithmeticError):
        attr.check(defects, "state", np.array([float("nan")]))


def test_teacher_and_student_linear_ablation():
    torch.manual_seed(90004)
    student = sim.Student("linear")
    x = torch.tensor([[1., .2], [.4, 1.]], dtype=torch.float64)
    w = torch.ones(2, 4, dtype=x.dtype)
    torch.testing.assert_close(student.decode(x), x[:, 0])
    torch.testing.assert_close(student.fields(x, w)[2], w @ student.ports)
    student.max_iter = 1
    with pytest.raises(ArithmeticError):
        sim.predict(student, torch.ones(2, 30, dtype=x.dtype), w, 1)


def test_component_paths_reconcile_every_half_step():
    plant = sim.Plant("main", 90009)
    (_, w, _), origin, order = sim.generate(plant, 90010, 4)
    game = attr.game(plant, origin, w, order, {}, illustrate=True)
    for name in ("empty", "full"):
        path = game["paths"][name]
        assert len(path) == 24
        previous = plant.decode(origin)[0].item()
        for row in path:
            assert row["output"]-previous == pytest.approx(sum(row[k] for k in
                ("interaction", "resistance", "forcing", "projected", "chain")), abs=1e-12)
            assert row["state_residual"] < 1e-8 and abs(row["energy_residual"]) < 1e-8
            previous = row["output"]
    assert game["paths"]["full"][-1]["output"] == pytest.approx(game["prediction"][0, -1])
    assert game["paths"]["empty"][-1]["forcing"] == 0.
