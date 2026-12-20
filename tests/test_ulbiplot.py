"""Invariants of E17 Part B, the UMAP-based local biplot of the trajectory attributions (Unemployment_Forecast.ulbiplot)."""
import numpy as np
import pytest

from Unemployment_Forecast import ulbiplot as U

NAMES = ["own unemployment history", "youth and prime-age unemployment", "participation and employment",
         "long-term unemployment share", "education composition", "unemployment by education", "labour-market flows",
         "regime flags (break, COVID)", "country identity"]


def test_country_identity_left_out():
    rng = np.random.default_rng(0)
    level, shape = rng.normal(size=(5, 9)), rng.normal(size=(5, 9))
    X, names = U.features(level, shape, NAMES)
    assert X.shape == (5, 16) and len(names) == 16
    assert not any("country identity" in n for n in names)
    keep = [i for i, n in enumerate(NAMES) if n != "country identity"]
    assert np.array_equal(X[:, :8], level[:, keep]) and np.array_equal(X[:, 8:], shape[:, keep])


def test_n_neighbors_is_the_rounded_half_square_root():
    assert U.n_neighbors(252) == 8
    assert U.n_neighbors(100) == 5 and U.n_neighbors(4) == 1


def test_relabelling_moves_economies_whole():
    econ_groups = np.array([0] * 5 + [1] * 2 + [2] * 3)
    perms = U.block_relabellings(econ_groups, 200, seed=0)
    assert perms.shape == (200, 10)
    assert all(np.array_equal(np.sort(p), np.sort(econ_groups)) for p in perms)
    assert not all(np.array_equal(p, econ_groups) for p in perms)
    assert np.array_equal(perms, U.block_relabellings(econ_groups, 200, seed=0))
    point_econ = np.repeat(np.arange(10), 3)                   # three trajectories per economy
    labels = U.point_labels(perms[7], point_econ)
    for e in range(10):
        assert len(set(labels[point_econ == e])) == 1
    assert np.array_equal(np.bincount(labels, minlength=3), 3 * np.bincount(econ_groups, minlength=3))


def test_identical_partitions_ami_one_and_p_formula():
    a = np.array([0, 0, 1, 1, 2, 2, 2])
    assert U.ami(a, a) == pytest.approx(1.0)
    assert U.ami(a, (a + 1) % 3) == pytest.approx(1.0)
    assert U.p_value(0.5, np.array([0.1, 0.6, 0.5])) == pytest.approx(3 / 4)
    assert U.p_value(0.9, np.zeros(9999)) == pytest.approx(1 / 10000)
    econ_groups = np.array([0] * 6 + [1] * 3 + [2] * 3)
    point_econ = np.repeat(np.arange(12), 4)
    clusters = U.point_labels(econ_groups, point_econ)
    r = U.relabelling_test(clusters, point_econ, econ_groups, relabellings=199, seed=0)
    assert r["ami"] == pytest.approx(1.0) and r["p_value"] == pytest.approx((1 + r["at_least"]) / 200)
    assert r["p_value"] < 0.05 and r["null_median"] < r["ami"] and r["ari"] == pytest.approx(1.0)


def test_cluster_count_by_max_silhouette():
    rng = np.random.default_rng(0)
    centres = np.array([[0, 0], [10, 0], [0, 10], [10, 10]])
    Z = np.concatenate([c + rng.normal(0, .3, (25, 2)) for c in centres])
    out = U.choose_clusters(Z)
    assert out["k"] == 4 and set(out["silhouettes"]) == {3, 4, 5, 6}
    assert out["silhouettes"][4] == max(out["silhouettes"].values())
    assert len(set(out["labels"])) == 4


def test_biplot_is_the_cluster_pca():
    """As the authors' LocalBiplot.biplot2D: PCA scores U S, loadings V, explained variance s^2 / (n - 1)."""
    rng = np.random.default_rng(1)
    Xd = rng.normal(size=(30, 16))
    T, V, ev = U.svd_biplot(Xd)
    assert T.shape == (30, 2) and V.shape == (16, 2) and ev.shape == (2,)
    u, s, vt = np.linalg.svd(Xd - Xd.mean(0), full_matrices=False)
    assert np.allclose(np.abs(T), np.abs(u[:, :2] * s[:2]), atol=1e-10)
    assert np.allclose(T @ V.T, (u[:, :2] * s[:2]) @ vt[:2], atol=1e-10)
    assert np.allclose(ev, s[:2] ** 2 / (len(Xd) - 1))


def test_ranking_is_the_authors_sign_free_relevance():
    """Eq. 7 as the authors' code computes it: softmax over features of sum_k |V_pk ev_k|; a flipped singular vector
    leaves it unchanged."""
    rng = np.random.default_rng(4)
    V, ev = rng.normal(size=(16, 2)), np.array([3.0, 1.0])
    rel = U.ranking(V, ev)
    raw = np.abs(V * ev).sum(1)
    assert np.allclose(rel, np.exp(raw) / np.exp(raw).sum())
    assert np.allclose(U.ranking(V * np.array([1.0, -1.0]), ev), rel)


def test_alignment_source_is_minmax_scaled_scores():
    """The affine map runs from the cluster's PCA scores scaled to [-1, 1] per axis to its UMAP coordinates."""
    rng = np.random.default_rng(5)
    X = rng.normal(size=(40, 16))
    Z = rng.normal(size=(40, 2))
    labels = np.repeat([0, 1], 20)
    out = U.local_biplots(X, Z, labels, [f"f{i}" for i in range(16)])
    for d, b in out.items():
        src = np.asarray(b["source"])
        assert np.allclose(src.min(0), -1.0) and np.allclose(src.max(0), 1.0)
        T, _, _ = U.svd_biplot(X[labels == d])
        assert np.allclose(src, U.minmax(T))
        assert b["error_aligned"] == pytest.approx(U.affine_align(src, Z[labels == d])["error_aligned"])


def test_affine_alignment_not_worse_than_identity():
    rng = np.random.default_rng(2)
    T = rng.normal(size=(40, 2))
    M, t = np.array([[0.0, -2.0], [1.5, 0.3]]), np.array([4.0, -1.0])
    Z = T @ M + t + rng.normal(0, 0.01, (40, 2))
    fit = U.affine_align(T, Z)
    assert fit["error_aligned"] <= fit["error_identity"]
    assert np.allclose(fit["linear"], M, atol=0.02) and np.allclose(fit["translation"], t, atol=0.02)
    same = U.affine_align(T, T)
    assert same["error_aligned"] == pytest.approx(0.0, abs=1e-10) and same["error_identity"] == 0.0


def test_local_biplot_per_cluster():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 16))
    Z = rng.normal(size=(60, 2))
    labels = np.repeat([0, 1, 2], 20)
    names = [f"f{i}" for i in range(16)]
    out = U.local_biplots(X, Z, labels, names)
    assert sorted(out) == [0, 1, 2]
    for d, b in out.items():
        assert np.array(b["arrows"]).shape == (16, 2) and len(b["ranking"]) == 16
        assert b["error_aligned"] <= b["error_identity"] and b["n"] == 20
        assert np.allclose(b["centre"], Z[labels == d].mean(0))
        assert set(b["leading"]) <= set(names) and len(b["leading"]) == 3


def test_phase_angle_counterclockwise_with_u_on_x():
    assert U.phase_angle(np.array([1.0, 0.0]), np.zeros(2)) == pytest.approx(0.0)
    assert U.phase_angle(np.array([0.0, 1.0]), np.zeros(2)) == pytest.approx(90.0)
    assert U.phase_angle(np.array([0.0, -1.0]), np.zeros(2)) == pytest.approx(270.0)
    assert U.phase_angle(np.array([2.0, 1.0]), np.array([1.0, 1.0])) == pytest.approx(0.0)


def test_ta2_verdict_follows_matrix():
    assert U.ta2_verdict([0.01] * 4 + [0.2], 0.3, 0.0) == "supported"
    assert U.ta2_verdict([0.01, 0.02, 0.3, 0.4, 0.5], 0.3, 0.0) == "partially_supported"
    assert U.ta2_verdict([0.01, 0.2, 0.3, 0.4, 0.5], 0.0, 0.01) == "not_supported"
    assert U.ta2_verdict([0.2] * 5, 0.05, 0.01) == "inconclusive"


def test_embedding_is_two_dimensional_and_seeded():
    rng = np.random.default_rng(4)
    X = np.concatenate([rng.normal(0, 1, (30, 16)), rng.normal(6, 1, (30, 16))])
    Z0, Z0b = U.embed(X, 0), U.embed(X, 0)
    assert Z0.shape == (60, 2) and np.allclose(Z0, Z0b)
    assert 0.5 < U.trust(X, Z0) <= 1.0
