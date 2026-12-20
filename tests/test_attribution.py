"""Invariants of E17 Part A, the exact group attribution of the E16 forecast trajectories (Unemployment_Forecast.attribution).

Unit tests use synthetic games and files only. One integration test runs the whole E17 report into a scratch
directory from the stored held-out files and is skipped when they are absent.
"""
import itertools
import json
import math

import numpy as np
import pytest

from Unemployment_Forecast import attribution as A


# ---------------------------------------------------------------- an exact Shapley game, brute force

def shapley(value, players: int) -> np.ndarray:
    """Exact Shapley values of a game whose value(subset) is a vector of outputs."""
    out = np.zeros((players, len(value(frozenset()))))
    for i in range(players):
        rest = [j for j in range(players) if j != i]
        for r in range(players):
            for s in itertools.combinations(rest, r):
                w = math.factorial(r) * math.factorial(players - r - 1) / math.factorial(players)
                out[i] += w * (value(frozenset(s) | {i}) - value(frozenset(s)))
    return out


def network(x):
    """A small multi-horizon forecaster of 4 outputs over 3 input groups, with interactions (not linear)."""
    a, b, c = x
    return np.array([0.3 + a + 0.5 * b * c, 0.1 + 0.8 * a - b + c ** 2, a * b - 0.2 * c, 1.5 * c + 0.3 * a * c])


X = np.array([0.7, -1.2, 0.4])


def masked(subset):
    """Absent groups set to missing (zero), as the network's masks do."""
    return network(np.array([X[g] if g in subset else 0.0 for g in range(3)]))


def test_level_and_shape_efficiency():
    phi = shapley(masked, 3)                                   # (groups, horizons)
    empty, path, origin = masked(frozenset()), masked(frozenset({0, 1, 2})), 5.25
    lev, shp = A.efficiency_residuals(phi[None], empty[None], np.array([origin]), path[None] + origin)
    assert lev.shape == shp.shape == (1,)
    assert abs(lev[0]) < 1e-12 and abs(shp[0]) < 1e-12
    broken = phi.copy()
    broken[0, 3] += 1e-3
    lev, shp = A.efficiency_residuals(broken[None], empty[None], np.array([origin]), path[None] + origin)
    assert abs(shp[0]) == pytest.approx(1e-3) and abs(lev[0]) == pytest.approx(2.5e-4)


def test_level_and_shape_linear():
    """The level and shape games attributed directly equal the mean over h and the h4 - h1 difference of the
    per-horizon values (Shapley values are linear in the attributed output)."""
    phi = shapley(masked, 3)
    direct_level = shapley(lambda s: np.array([A.level(masked(s))]), 3)[:, 0]
    direct_shape = shapley(lambda s: np.array([A.shape(masked(s))]), 3)[:, 0]
    assert np.allclose(A.level(phi), direct_level, atol=1e-12)
    assert np.allclose(A.shape(phi), direct_shape, atol=1e-12)
    two = np.stack([phi, 2 * phi])
    assert np.allclose(A.level(two[0] + two[1]), A.level(two[0]) + A.level(two[1]))


def test_origin_level_is_the_constant_offset():
    level, spread = A.origin_level(np.array([np.nan, 6.0, 6.5, 7.0]), np.array([np.nan, 1.0, 1.5, 2.0]))
    assert level == pytest.approx(5.0) and spread == pytest.approx(0.0)
    with pytest.raises(ValueError):
        A.origin_level(np.full(4, np.nan), np.full(4, np.nan))


# ---------------------------------------------------------------- stored files, h1 reproduction

def fold_files(tmp_path, keys_by_year):
    """Synthetic shapley.npz / unrounded.npz per fold year, one row per "CTRY|origin" key."""
    rng = np.random.default_rng(0)
    groups = np.array([g for g, _, _ in A.GROUP_ROWS])
    shap, unr = {}, {}
    for year, keys in keys_by_year.items():
        n = len(keys)
        phi, empty = rng.normal(0, .3, (n, 9, 4)), rng.normal(0, .1, (n, 4)).astype(np.float32)
        base = rng.uniform(3, 9, n)
        y = rng.normal(0, .3, (n, 4))
        path = base[:, None] + empty + phi.sum(1)
        d = tmp_path / str(year)
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / "shapley.npz", groups=groups, horizons=np.arange(1, 5), keys=np.array(keys), phi=phi,
                 empty=empty, y=y)
        seeds = {f"hybrid|LSTNet core + highway|data|{s}": path for s in (801, 802, 803)}
        np.savez(d / "unrounded.npz", __keys__=np.array(keys), __y__=y + base[:, None], **seeds)
        shap[year], unr[year] = d / "shapley.npz", d / "unrounded.npz"
    return shap, unr


def test_h1_reproduces_stored_e14(tmp_path):
    shap, unr = fold_files(tmp_path, {2023: ["AUT|8091", "AUT|8092"], 2024: ["AUT|8095"]})
    trajs = [dict(country="AUT", origin=o, fold=(o + 1) // 4, f=None) for o in (8091, 8092, 8095)]
    for t in trajs:
        z = np.load(unr[t["fold"]])
        i = list(z["__keys__"]).index(f"AUT|{t['origin']}")
        t["f"] = z["hybrid|LSTNet core + highway|data|801"][i]
    recs = A.read_attributions(trajs, shap, unr)
    assert len(recs) == 3 and recs[2]["fold"] == 2024
    assert np.max(A.h1_reproduction(recs, shap)) == 0.0
    lev, shp = A.efficiency_residuals(np.stack([r["phi"] for r in recs]), np.stack([r["empty"] for r in recs]),
                                      np.array([r["origin_level"] for r in recs]), np.stack([r["path"] for r in recs]))
    assert np.max(np.abs(lev)) < 1e-6 and np.max(np.abs(shp)) < 1e-6
    recs[1]["phi"] = recs[1]["phi"].copy()
    recs[1]["phi"][4, 0] += 2e-6
    res = A.h1_reproduction(recs, shap)
    assert res[1] == pytest.approx(2e-6) and res[0] == 0.0


def test_more_than_one_exclusion_stops_reading():
    keys = [("AUT", 1), ("FIN", 1), ("SVN", 1)]
    zero = np.zeros(3)
    one = A.exclusions(keys, np.array([0, 5e-6, 0]), zero, zero)
    assert [e["key"] for e in one["excluded"]] == [("FIN", 1)] and not one["stopped"]
    assert one["excluded"][0]["residual"] == pytest.approx(5e-6)
    two = A.exclusions(keys, np.array([0, 5e-6, 0]), zero, np.array([0, 0, 3e-6]))
    assert len(two["excluded"]) == 2 and two["stopped"]
    assert A.exclusions(keys, zero, zero, zero) == dict(excluded=[], stopped=False)
    assert A.ta1_verdict({}, 12, stopped=True).startswith("inconclusive")


# ---------------------------------------------------------------- shares and the A2 test

def test_shares_of_absolute_attribution():
    vals = np.array([[1.0, -1.0, 2.0], [0.0, 3.0, -1.0], [2.0, 2.0, 0.0]])
    sh = A.abs_shares(vals, ["E", "E", "B"], ("E", "B"))
    assert np.allclose(sh["E"], [1 / 8, 4 / 8, 3 / 8]) and np.allclose(sh["B"], [.5, .5, 0])
    rows = A.row_shares(vals)
    assert np.allclose(rows.sum(1), 1) and np.allclose(rows[0], [.25, .25, .5])


def test_rank_biserial_matches_signed_ranks():
    assert A.rank_biserial(np.array([1.0, 2.0, 3.0])) == 1.0
    assert A.rank_biserial(np.array([-1.0, -2.0])) == -1.0
    # ranks of |d| = 1, 2, 3, 4; positive ranks 1 + 4 = 5, negative 2 + 3 = 5
    assert A.rank_biserial(np.array([0.1, -0.2, -0.3, 0.4])) == pytest.approx(0.0)
    assert A.rank_biserial(np.array([0.0, 0.5, -0.1])) == pytest.approx((2 - 1) / 3)    # zeros dropped


def pairs(n, shift):
    rng = np.random.default_rng(n)
    out = {}
    for i in range(n):
        cov = rng.dirichlet(np.ones(9))
        mis = cov.copy()
        mis[0] += shift * (1 + 0.1 * i)
        out[f"E{i:02d}"] = (mis / mis.sum(), cov)
    return out


def test_pairing_needs_ten_economies():
    names = [label for _, label, _ in A.GROUP_ROWS]
    few = A.a2_test(pairs(9, 0.5), names, draws=200)
    assert all(not r["tested"] and r["p_value"] is None and r["p_adjusted"] is None for r in few.values())
    assert all(r["n"] == 9 for r in few.values())
    assert A.ta1_verdict(few, 9, stopped=False).startswith("inconclusive")
    many = A.a2_test(pairs(12, 0.5), names, draws=200)
    first = many[names[0]]
    assert first["tested"] and first["n"] == 12
    assert first["p_value"] == pytest.approx(2 / 2 ** 12)      # exact two-sided, all twelve differences positive
    assert first["rank_biserial"] == 1.0 and first["p_adjusted"] <= 9 * first["p_value"]
    assert A.ta1_verdict(many, 12, stopped=False) in ("supported", "partially_supported")
    flat = A.a2_test({k: (v[1], v[1]) for k, v in pairs(12, 0).items()}, names, draws=200)
    assert A.ta1_verdict(flat, 12, stopped=False) == "not_supported"


def test_ta1_partial_when_the_interval_spans_zero():
    rows = {"g": dict(tested=True, p_adjusted=0.01, ci_low=-0.1, ci_high=0.8),
            "h": dict(tested=True, p_adjusted=0.5, ci_low=-0.5, ci_high=0.5)}
    assert A.ta1_verdict(rows, 10, stopped=False) == "partially_supported"
    rows["g"]["ci_low"] = 0.2
    assert A.ta1_verdict(rows, 10, stopped=False) == "supported"


# ---------------------------------------------------------------- integration on the stored run

STORED = all((A.H.RESULTS / "runs" / str(y) / f).exists() for y in A.H.FOLDS for f in ("shapley.npz", "unrounded.npz"))


@pytest.mark.skipif(not STORED, reason="the stored held-out run is absent")
def test_report_on_the_stored_run(tmp_path):
    """Smoke of the whole E17 report on the stored files, one UMAP seed and few relabellings, into scratch."""
    out = A.report(out=tmp_path, seeds=(0,), relabellings=99, draws=200, figures=False)
    s = json.loads((tmp_path / "e17" / "summary.json").read_text())
    assert s["trajectories"] == 252 and not s["checks"]["stopped"]
    assert s["checks"]["level"]["largest_residual"] < A.TOLERANCE
    assert s["checks"]["shape"]["largest_residual"] < A.TOLERANCE
    assert s["checks"]["h1"]["largest_residual"] == 0.0
    assert out["TA1"] and out["TA2"]
    sig = json.loads((tmp_path / "significance-e17.json").read_text())
    assert [r["comparison"] for r in sig] == [f"E17-TA1-{slug}" for _, _, slug in A.GROUP_ROWS] + ["E17-TA2-ami"]
    for name in ("e17-shares", "e17-checks", "e17-a2", "e17-stability", "e17-clusters", "e17-significance"):
        assert (tmp_path / "e17" / "tables" / f"{name}.md").exists()
        assert (tmp_path / "e17" / "tables" / f"{name}.csv").exists()
    assert (tmp_path / "illustrative" / "e17-examples.json").exists()
    assert (tmp_path / "illustrative" / "e17-embedding.npz").exists()


def test_nan_residual_is_excluded():
    """A residual that is not a number breaks its check (v12: a trajectory that breaks either check is excluded)."""
    out = A.exclusions(["X|1", "Y|2"], [float("nan"), 0.0], [0.0, 0.0], [0.0, 0.0])
    assert [e["key"] for e in out["excluded"]] == ["X|1"] and not out["stopped"]


def test_per_horizon_efficiency_residual():
    """Beside the h1 reproduction (by construction), each horizon's values sum to its forecast minus the origin."""
    phi = np.zeros((1, 9, 4)); phi[0, 0] = [1.0, 2.0, 3.0, 4.0]
    empty = np.array([[0.5, 0.5, 0.5, 0.5]]); origin = np.array([10.0])
    path = np.array([[11.5, 12.5, 13.5, 14.5]])
    assert A.per_horizon_residuals(phi, empty, origin, path) == pytest.approx(0.0)
    path[0, 2] += 0.25
    assert A.per_horizon_residuals(phi, empty, origin, path) == pytest.approx(0.25)


def test_e14_shares_by_e16_group(tmp_path):
    """E14's absolute attribution pooled over E16's groups: shares are ratios of pooled sums, scored cells only."""
    phi = np.zeros((3, 9, 4)); phi[0, 0, :] = 1.0; phi[1, 1, :] = 3.0; phi[2, 0, :] = -1.0; phi[2, 1, :] = 1.0
    y = np.ones((3, 4)); y[2, 3] = np.nan
    f = tmp_path / "shapley.npz"
    np.savez(f, groups=np.array([f"g{i}" for i in range(9)]), keys=np.array(["AAA|1", "BBB|1", "CCC|1"]), phi=phi,
             empty=np.zeros((3, 4)), y=y)
    names, sh = A.e14_shares_by([f], {"AAA": "Europe", "BBB": "Europe", "CCC": "Latin America"}.get)
    assert names == [f"g{i}" for i in range(9)]
    assert sh["Europe"][0, 0] == pytest.approx(0.25) and sh["Europe"][1, 0] == pytest.approx(0.75)
    assert sh["Latin America"][0, 0] == pytest.approx(0.5) and np.isnan(sh["Latin America"][:, 3]).all()


def test_manifest_records_commit_and_libraries():
    m = A.manifest()
    assert {"git", "module", "libraries"} <= set(m)
    assert {"numpy", "scipy", "scikit-learn", "umap-learn", "numba", "pynndescent"} <= set(m["libraries"])
