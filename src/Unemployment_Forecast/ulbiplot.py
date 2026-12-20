"""E17 Part B of experiments protocol v12: the UMAP-based local biplot of the trajectory attributions.

The local biplot of Pérez-Rosero, Manrique-Cabezas et al. (Computation 2025, 13, 116; ingested at
guidance/related-work/perezrosero2025biplots/), applied to the attribution vectors of the 252 held-out trajectories
instead of the raw inputs, so that every biplot arrow is an input group:

- the point of a trajectory is its 16 attribution values, level and shape of the eight input groups other than country
  identity, in percentage points and unscaled;
- UMAP in two dimensions, minimum distance 0.75, n_neighbors = round(0.5 sqrt(N)) (8 for 252), Euclidean, UMAP seeds
  0-4; `compatibility_layout=True` keeps umap-learn 0.6's legacy 0.5.x pipeline, the release family the paper used;
- K-means on the layout with 3 to 6 clusters and 10 initialisations (random_state 0), the count with the largest mean
  silhouette (paper Eq. 5);
- per cluster, the SVD biplot of the centred cluster matrix, B_d = V S^0.5 (paper, after Eq. 5), aligned to the
  cluster's UMAP coordinates by the affine map of Eq. 6, and the ranking lambda_d = B_d 1 of Eq. 7.

Reading of Eq. 6 (the paper is ambiguous): as printed, gamma_d, nu_d in R minimise ||gamma_d B_d + nu_d - B_d||_F,
which is solved by gamma_d = 1, nu_d = 0 and aligns nothing, while the text says the map composes "rotation, dilation,
shears, and translation". This module takes the least-squares affine map (a 2x2 linear part and a translation) from
the cluster's SVD scores U S^0.5 to its UMAP coordinates, and applies its linear part to B_d to draw the arrows from
the cluster's UMAP centroid. Eq. 7 is applied to B_d as printed, with the sign of each singular pair fixed so that its
largest-magnitude loading is positive; the leading input groups are the three largest |lambda_d|.

B1 tests the agreement of the clusters with the three E16 groups (adjusted mutual information, ARI beside) against
9,999 relabellings of the 28 economies into groups of the same sizes, each economy's trajectories moving together
(Winkler et al. 2015), generator seed 0; B2 repeats it per UMAP seed with the trustworthiness at 8 neighbours; B3
clusters the 16 raw values with seed 0's count; B4 colours seed 0's layout by group, TR3 status and the cycle phase at
the origin on E13's long-term share plane.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v12.md",
    "sections": ["E17"],
    "experiments": ["E17"],
    "invariants": ["country_identity_left_out", "n_neighbors_is_the_rounded_half_square_root",
                   "relabelling_moves_economies_whole", "identical_partitions_ami_one_and_p_formula",
                   "cluster_count_by_max_silhouette", "biplot_ranking_one_per_feature",
                   "affine_alignment_not_worse_than_identity", "local_biplot_per_cluster",
                   "phase_angle_counterclockwise_with_u_on_x", "ta2_verdict_follows_matrix",
                   "embedding_is_two_dimensional_and_seeded"],
}

EXCLUDED_GROUP = "country identity"
MIN_DIST = 0.75
SEEDS = (0, 1, 2, 3, 4)
CLUSTERS = (3, 4, 5, 6)
N_INIT = 10
KMEANS_SEED = 0
RELABELLINGS = 9999
RELABEL_SEED = 0
ALPHA = 0.05
LEADING = 3
LTU_PLANE = "LTU plane (u, long-term share)"
PLANE_CUTOFF = 2023 * 4                 # E13: standardization and pooled centre fitted on data through 2022


# ---------------------------------------------------------------- features

def features(level: np.ndarray, shape: np.ndarray, names) -> tuple:
    """The 16 attribution values of each trajectory, level then shape of the eight input groups other than country
    identity (pp, unscaled), and their names."""
    keep = [i for i, n in enumerate(names) if n.lower() != EXCLUDED_GROUP]
    X = np.concatenate([np.asarray(level)[:, keep], np.asarray(shape)[:, keep]], axis=1)
    return X, [f"{names[i]} (level)" for i in keep] + [f"{names[i]} (shape)" for i in keep]


def n_neighbors(n: int) -> int:
    """The paper's rounded half square root of N (round half up)."""
    return max(1, int(math.floor(0.5 * math.sqrt(n) + 0.5)))


# ---------------------------------------------------------------- embedding and clustering

def embed(X: np.ndarray, seed: int, neighbours: int | None = None, min_dist: float = MIN_DIST) -> np.ndarray:
    import umap
    k = n_neighbors(len(X)) if neighbours is None else neighbours
    model = umap.UMAP(n_components=2, n_neighbors=k, min_dist=min_dist, metric="euclidean", random_state=seed,
                      n_jobs=1, compatibility_layout=True)
    return np.asarray(model.fit_transform(np.asarray(X, dtype=np.float64)), dtype=np.float64)


def trust(X: np.ndarray, Z: np.ndarray, neighbours: int | None = None) -> float:
    from sklearn.manifold import trustworthiness
    return float(trustworthiness(X, Z, n_neighbors=n_neighbors(len(X)) if neighbours is None else neighbours))


def choose_clusters(Z: np.ndarray, ks=CLUSTERS, n_init: int = N_INIT, random_state: int = KMEANS_SEED) -> dict:
    """K-means for every count in `ks`; the count with the largest mean silhouette (the first on a tie)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    fits, sil = {}, {}
    for k in ks:
        labels = KMeans(n_clusters=k, n_init=n_init, random_state=random_state).fit_predict(Z)
        fits[k], sil[k] = labels, float(silhouette_score(Z, labels))
    best = max(ks, key=lambda k: (sil[k], -k))
    return dict(k=best, labels=fits[best], silhouettes=sil)


def kmeans(X: np.ndarray, k: int, n_init: int = N_INIT, random_state: int = KMEANS_SEED) -> np.ndarray:
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=k, n_init=n_init, random_state=random_state).fit_predict(X)


# ---------------------------------------------------------------- agreement with the groups (B1)

def ami(a, b) -> float:
    from sklearn.metrics import adjusted_mutual_info_score
    return float(adjusted_mutual_info_score(a, b))


def ari(a, b) -> float:
    from sklearn.metrics import adjusted_rand_score
    return float(adjusted_rand_score(a, b))


def block_relabellings(econ_groups: np.ndarray, relabellings: int = RELABELLINGS, seed: int = RELABEL_SEED) -> np.ndarray:
    """`relabellings` assignments of the economies into groups of the same sizes: row r is a permutation of the
    economies' group labels (one exchangeability block per economy), drawn with numpy's generator `seed`."""
    rng = np.random.default_rng(seed)
    g = np.asarray(econ_groups)
    return np.stack([rng.permutation(g) for _ in range(relabellings)])


def point_labels(econ_assignment: np.ndarray, point_econ: np.ndarray) -> np.ndarray:
    """The group of every trajectory under an assignment of its economy: an economy's trajectories move together."""
    return np.asarray(econ_assignment)[np.asarray(point_econ)]


def p_value(observed: float, null) -> float:
    """One-sided relabelling p-value counting the observed labelling: (1 + #{null >= observed}) / (1 + B)."""
    null = np.asarray(null)
    return float((1 + np.sum(null >= observed - 1e-12)) / (1 + len(null)))


def relabelling_test(clusters, point_econ, econ_groups, relabellings: int = RELABELLINGS, seed: int = RELABEL_SEED,
                     perms: np.ndarray | None = None) -> dict:
    groups = point_labels(econ_groups, point_econ)
    obs = ami(clusters, groups)
    perms = block_relabellings(econ_groups, relabellings, seed) if perms is None else perms
    null = np.array([ami(clusters, point_labels(p, point_econ)) for p in perms])
    at_least = int(np.sum(null >= obs - 1e-12))
    return dict(ami=obs, ari=ari(clusters, groups), p_value=p_value(obs, null), at_least=at_least,
                relabellings=len(null), null_median=float(np.median(null)),
                null_q95=float(np.quantile(null, 0.95)))


def ta2_verdict(ps, ami0: float, null_median0: float, alpha: float = ALPHA) -> str:
    """v12 hypothesis matrix for TA2 over the five UMAP seeds."""
    below = sum(p < alpha for p in ps)
    if below >= 4:
        return "supported"
    if below >= 2:
        return "partially_supported"
    return "not_supported" if ami0 <= null_median0 else "inconclusive"


# ---------------------------------------------------------------- the local biplot (paper Eqs. 5-7)

def svd_biplot(Xd: np.ndarray) -> tuple:
    """The cluster's two-component PCA, as the authors' LocalBiplot.biplot2D computes it: scores T = U S, loadings
    V and explained variances s^2 / (n - 1) of the centred cluster matrix (T V' is its rank-2 approximation)."""
    C = np.asarray(Xd, dtype=np.float64) - np.mean(Xd, axis=0)
    u, s, vt = np.linalg.svd(C, full_matrices=False)
    u, s, v = u[:, :2], s[:2], vt[:2].T
    if len(s) < 2:                                       # one row or one column: pad the second axis with zeros
        u, s, v = np.pad(u, ((0, 0), (0, 2 - len(s)))), np.pad(s, (0, 2 - len(s))), np.pad(v, ((0, 0), (0, 2 - len(s))))
    return u * s, v, s ** 2 / max(len(C) - 1, 1)


def minmax(T: np.ndarray) -> np.ndarray:
    """Each column scaled to [-1, 1], as the authors scale the PCA scores before the affine alignment (a constant
    column maps to 0)."""
    T = np.asarray(T, dtype=np.float64)
    lo, hi = T.min(0), T.max(0)
    span = np.where(hi > lo, hi - lo, 1.0)
    return np.where(hi > lo, 2 * (T - lo) / span - 1, 0.0)


def affine_align(T: np.ndarray, Z: np.ndarray) -> dict:
    """Least-squares affine map Z ~ T M + t (Eq. 6 read as rotation, dilation, shear and translation), with the
    Frobenius error of the aligned scores and of the scores unaligned (M = I, t = 0)."""
    design = np.hstack([T, np.ones((len(T), 1))])
    W = np.linalg.lstsq(design, Z, rcond=None)[0]
    M, t = W[:2], W[2]
    return dict(linear=M, translation=t, error_aligned=float(np.linalg.norm(Z - (T @ M + t))),
                error_identity=float(np.linalg.norm(Z - T)))


def ranking(V: np.ndarray, ev: np.ndarray) -> np.ndarray:
    """Eq. 7 as the authors' code computes it: the softmax over features of sum_k |V_pk ev_k|, which no sign
    convention of the singular vectors can change."""
    raw = np.abs(np.asarray(V) * np.asarray(ev)).sum(1)
    e = np.exp(raw - raw.max())
    return e / e.sum()


def local_biplots(X: np.ndarray, Z: np.ndarray, labels: np.ndarray, names) -> dict:
    """Per cluster, as the authors' LocalBiplot.local_biplot2D: its PCA biplot, the affine map from its PCA scores
    scaled to [-1, 1] to its UMAP coordinates, the aligned arrows (V_d times the map's linear part) drawn from its
    UMAP centroid, the Eq. 7 relevance and its three leading features by relevance."""
    out = {}
    for d in sorted(set(int(x) for x in labels)):
        idx = np.asarray(labels) == d
        T, V, ev = svd_biplot(X[idx])
        src = minmax(T)
        fit = affine_align(src, Z[idx])
        rel = ranking(V, ev)
        order = np.argsort(-rel, kind="stable")
        out[d] = dict(n=int(idx.sum()), centre=Z[idx].mean(0), loadings=V, explained_variance=ev, source=src,
                      arrows=V @ fit["linear"], linear=fit["linear"], translation=fit["translation"],
                      error_aligned=fit["error_aligned"], error_identity=fit["error_identity"], ranking=rel,
                      leading=[names[i] for i in order[:LEADING]])
    return out


# ---------------------------------------------------------------- cycle phase at the origin (B4)

def phase_angle(z: np.ndarray, centre: np.ndarray) -> float:
    """Angle in degrees [0, 360) of a point around the centre, counterclockwise with unemployment on the x axis
    (E13's convention, explain3: w > 0 counterclockwise with the first variable on the x axis)."""
    d = np.asarray(z, dtype=np.float64) - np.asarray(centre, dtype=np.float64)
    return float(math.degrees(math.atan2(d[1], d[0])) % 360.0)


PHASE_CHILD = r'''
import json, os, sys, numpy as np
sys.path.insert(0, os.getcwd())
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import explain3 as e3
keys = json.loads(open(sys.argv[1]).read())
pair = e3.PLANES[sys.argv[3]]
Z, DZ, own, std = e3.plane(pair, until=int(sys.argv[4]))
centre = Z.mean(0)
last = max(o for _, o in keys) + 1
ma = {c: e3.averages(c, pair, last) for c in sorted({c for c, _ in keys})}
points = {}
for c, o in keys:
    p = None
    if c in std and o in ma[c]:
        mu, sd = std[c]
        p = ((ma[c][o] - mu) / sd).tolist()
    points[f"{c}|{o}"] = p
json.dump(dict(points=points, centre=centre.tolist(), pair=list(pair), economies=sorted(std),
               fit_points=int(len(Z))), open(sys.argv[2], "w"))
'''


def cycle_points(keys: list) -> dict:
    """Each trajectory's standardized point on E13's long-term share plane at its origin, by E13's own code
    (`datasets/mixed-panel/explain3.py`: four-quarter moving averages, breaks skipped, within-economy standardization
    with the mean and sd of the averages through 2022), run in a separate interpreter on the v05 Eurostat snapshot as
    `heldout.child_lenses` runs E13; the pooled centre is the mean of the standardized points E13's fit uses through
    2022. A moving average at the origin uses quarters origin-3 .. origin only."""
    from Unemployment_Forecast import heldout as H
    with tempfile.TemporaryDirectory() as tmp:
        script, src, out = Path(tmp) / "child.py", Path(tmp) / "keys.json", Path(tmp) / "out.json"
        script.write_text(PHASE_CHILD)
        src.write_text(json.dumps([[c, int(o)] for c, o in keys]))
        env = dict(os.environ, MIXED_PANEL_EUROSTAT_RAW=str(H.RAW / "eurostat"))
        subprocess.run([sys.executable, str(script), str(src), str(out), LTU_PLANE, str(PLANE_CUTOFF)],
                       cwd=H.PIPELINE, env=env, check=True)
        res = json.loads(out.read_text())
    centre = np.array(res["centre"])
    res["phase"] = {k: None if p is None else phase_angle(np.array(p), centre) for k, p in res["points"].items()}
    return res


# ---------------------------------------------------------------- Part B

def part_b(X: np.ndarray, names: list, point_econ: np.ndarray, econ_groups: np.ndarray, seeds=SEEDS,
           relabellings: int = RELABELLINGS) -> dict:
    """B1-B3 over the UMAP seeds; the relabellings are drawn once (generator seed 0) and shared by every seed."""
    perms = block_relabellings(econ_groups, relabellings, RELABEL_SEED)
    k_nb = n_neighbors(len(X))
    per = {}
    for seed in seeds:
        Z = embed(X, seed, k_nb)
        cl = choose_clusters(Z)
        test = relabelling_test(cl["labels"], point_econ, econ_groups, perms=perms)
        per[seed] = dict(coords=Z, k=cl["k"], labels=cl["labels"], silhouettes=cl["silhouettes"],
                         silhouette=cl["silhouettes"][cl["k"]], trust=trust(X, Z, k_nb), **test)
    s0 = per[seeds[0]]
    raw = kmeans(X, s0["k"])
    from sklearn.metrics import silhouette_score
    raw_test = relabelling_test(raw, point_econ, econ_groups, perms=perms)
    b3 = dict(k=s0["k"], labels=raw, silhouette=float(silhouette_score(X, raw)), **raw_test)
    biplots = local_biplots(X, s0["coords"], s0["labels"], names)
    verdict = ta2_verdict([per[s]["p_value"] for s in seeds], s0["ami"], s0["null_median"]) \
        if len(seeds) == len(SEEDS) else "owed: all five UMAP seeds"
    return dict(seeds=per, raw=b3, biplots=biplots, verdict=verdict, n_neighbors=k_nb, relabellings=relabellings)
