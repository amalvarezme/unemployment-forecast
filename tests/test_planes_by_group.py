import numpy as np

from Unemployment_Forecast import planes_by_group as G


def spiral(n=80, turn=.3, decay=.02, phase=0.):
    M, z = np.eye(2) + np.array([[-decay, -turn], [turn, -decay]]), [np.array([np.cos(phase), np.sin(phase)])]
    for _ in range(n - 1):
        z.append(M @ z[-1])
    z = np.array(z)
    return z[:, 0], z[:, 1], np.arange(n - 1)


def test_the_pooled_fit_recovers_the_step_that_made_the_series():
    A = G.solve([G.moments(*spiral(phase=p)) for p in (0., 1., 2.)])
    assert np.allclose(A, [[-.02, -.3], [.3, -.02]]) and np.isclose(G.rotation(A), .3)


def test_the_contrast_of_opposite_turns_is_their_difference():
    units = {f"a{i}": spiral(phase=i) for i in range(3)} | {f"b{i}": spiral(turn=-.1, phase=i) for i in range(3)}
    d = G.contrast(units, {"a0", "a1", "a2"}, np.random.default_rng(0))
    assert np.isclose(d["difference"], .4) and np.allclose(d["interval"], .4)


def test_every_shift_is_counted_once_and_never_gives_zero():
    x, y, steps = spiral(n=24)
    p = G.every_shift(x, y, steps)
    assert 1 / 9 <= p <= 1 and np.isclose(p * 9, round(p * 9))
