# E17 code review (experiments-reviewer, 2026-12-19, commit 83751bb)

One blocker, in the protocol rather than the code (B1, an operator decision). Persisted by the orchestrator; the reviewer stretch has no write tool. Statuses record the orchestrator's correction batch.

## Ran

- pytest -q tests/test_attribution.py tests/test_ulbiplot.py: 21 passed
- pytest -q: 220 passed
- verify --revision v12: fidelity ok (experiments v12, proposal r25), undeclaredPlacement empty
- E17 report twice into scratch: byte-identical outputs except seconds and finished_utc, 37 s each

## Confirmed against v12

- level and shape definitions and both efficiency checks (3.91e-8, 9.16e-8)
- origin-level spread 0 on 252 trajectories
- TR3 status with tr3_hit(centred=True): 171 European trajectories, 27 missed
- per-economy aggregation, exact two-sided Wilcoxon, BH over nine groups, rank-biserial with a 2,000-draw economy bootstrap
- 16 features without country identity, unscaled pp; UMAP min_dist 0.75, 8 neighbours, compatibility_layout, seeds 0-4, n_jobs 1
- K-means 3-6 by silhouette, n_init 10; AMI primary, ARI beside; relabelling keeps 19/3/6 and moves economies whole; p = (1+#)/(1+9,999)
- every declared table, significance row (10, full key set) and illustrative item has a place to land

## Findings

- **B1** (blocker; operator decision owed): v12:440 justifies the 10-economy TA1 rule with 'below 10, the smallest exact p-value times nine does not fall below 0.05'; measured (scipy 1.18.1, exact two-sided Wilcoxon) the smallest p is 0.0078 at n=8 (x9 = 0.070), 0.0039 at n=9 (x9 = 0.035), 0.0020 at n=10 (x9 = 0.018). The run pairs exactly 9 European economies, so TA1 reads inconclusive only by this rule; at n=9 only a rank-biserial of exactly +-1 could pass BH, and the largest observed |r| is 0.467.
- **S1** (should-fix; fixed by the orchestrator): Eq. 7 leading groups depended on an arbitrary SVD sign (flipping the second singular vector changed the top 3 in all four seed-0 clusters). Now the authors' own relevance: softmax over input groups of sum_k |V_pk ev_k| (LocalBiplot.biplot2D, github.com/UN-GCPDS/Unemployment-Rate-Prediction), sign-free; tests test_biplot_is_the_cluster_pca and test_ranking_is_the_authors_sign_free_relevance.
- **S2** (should-fix; fixed by the orchestrator): Alignment ran from U S^0.5 scores; now from the cluster's PCA scores min-max scaled to [-1, 1], as the authors' local_biplot2D aligns them; arrows are the loadings times the fitted linear part. The affine map is fitted in closed form by least squares (the authors fit scale, shear, rotation and translation with scipy.optimize). Test test_alignment_source_is_minmax_scaled_scores.
- **S3** (should-fix; fixed by the orchestrator): E14 reference added by E16 group of economies (table e17-e14-reference-groups; summary a1.e14_reference_by_group). Test test_e14_shares_by_e16_group.
- **S4** (should-fix; fixed by the orchestrator): A NaN residual now breaks its check (not v <= tol). Test test_nan_residual_is_excluded.
- **S5** (should-fix; fixed by the orchestrator): summary.json carries a manifest (git state, module digests, python, numpy, scipy, scikit-learn, umap-learn, numba, pynndescent, matplotlib); the e17 extra pins numba 0.68.1 and pynndescent 0.8.2. Test test_manifest_records_commit_and_libraries.
- **N1** (note; addressed): The h1 reproduction holds by construction; a per-horizon efficiency residual (h1-h4) is now reported beside it (checks.per_horizon). Test test_per_horizon_efficiency_residual.
- **N2** (note; kept, to respect in the discussion): Below 10 paired economies the rows still carry a rank-biserial and bootstrap interval with null p-values; descriptive only, never read as evidence.
- **N3** (note; no change): TA1 matrix reading consistent with v12:449-450.
- **N4** (note; no change): One relabelling set shared by the five seeds and B3, per 'generator seed 0'.
- **N5** (note; no change): Cycle phase uses only observed data up to the origin (E13's backward moving average); 21 trajectories without phase (MKD, PER, SWE); workspace path dependence pre-existing (heldout.py:53).
- **N6** (note; no change): timing.json scales overstate the cost (estimate 136-204 s, measured 37 s); local either way.
- **N7** (note; no change): Nothing worth optimising (37 s CPU).
- **N8** (note; no change): Remote GPU not applicable: local CPU, no device code.
- **N9** (note; partly addressed): Test gaps: NaN case now tested; economy_pairs, _stopped, ta2_verdict median boundary and the cycle-phase child process still untested directly.
- **N10** (note; recorded here): AMI is sklearn's default average_method='arithmetic'.
- **N11** (note; no change): Figures clean: no titles, all saved through save_figure; paper_cli place not run.
