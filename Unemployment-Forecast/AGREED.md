# Agreed

## Ladder
- [x] Bind Unemployment-Forecast to proposal r13 and experiments v04 for the E5–E9 proof of concept; retire the r08 modules attribution, data, dynamics and forecast (kept in git history). Approved by the operator on 2026-12-16 ("Aprobar mapa"). `test_every_module_declares_provenance`
- [x] releases: quarterly linked release loader, 28 masks and eligibility (Data and evaluation); invariants history_ends_before_masked_release, absent_not_zero. `test_absent_not_zero`
- [x] bottleneck: equations 1–3 for E5; invariants sharp_within_outer_box, empty_box_refused. `test_empty_box_refused`
- [x] oracle: exact rational Charnes–Cooper LP oracle for equations 1–3 (E5); invariant oracle_matches_vertex_enumeration. `test_oracle_matches_vertex_enumeration`
- [x] cayley: equations 4–5 for E6; invariants skew_energy_balance, exact_range_contains_grid. `test_exact_range_contains_grid`
- [x] encoders: GRU and Transformer encoders for equation 4 (E7); invariant encoder_respects_mask. `test_encoder_respects_mask`
- [x] joint: equations 6–7 head, decision and loss; invariants declaration_clipped_and_coherent, loss_weights_fixed. `test_loss_weights_fixed`
- [x] refinement: nested disclosure audit and direct midpoint solve for equation 6, H5 (E6); invariants nesting_under_refinement, strict_sign_retained. `test_strict_sign_retained`
- [x] retraction: matched-quota retraction for equation 8, H6 (E7); invariants matched_counts_equal, ties_broken_by_iso_then_mask. `test_matched_counts_equal`
- [x] evaluation: circular block bootstrap, one-sided upper bounds and Holm for equation 8; invariants bootstrap_resamples_date_blocks, holm_monotone. `test_holm_monotone`
- [x] accounting: free three-output head, exact training, nonlinear and fixed-U projections for J1 (E8); invariants projection_feasible, exact_training_zero_violation. `test_exact_training_zero_violation`
- [x] monthly: Colombian national monthly benchmark for J2 (E9); invariants no_interpolation_to_monthly, break_resets_history. `test_break_resets_history`
- [x] baselines: seasonal persistence, OLS, regression with SARIMA errors as the declared conditional grid (v04 Statistical references), with statsmodels as a pinned cross-check and the v3 comparator; invariant baseline_uses_origin_information_only. `test_baseline_uses_origin_information_only`
- [x] Benchmark rewritten with one arm and one local pilot step per experiment E5–E9; seeded synthetic linked-release fixtures (tests/fixtures.py, E5 seeds 9101–9103) replace datasets/ph-forecast-toy-poc, which is a dynamics toy and not a linked-release fixture (operator, 2026-12-16, with the G-EXP-POC approval). `test_e5_agrees_with_the_oracle`

<!-- position revision=research-concept-hamiltonian-informed-neural-forecasting-of-unemployment-r13.md sha256=5421a741d9951a1c9d4443f444897e8ff6c440f593bbc7dd40ebddeea8b13efe derivedAt=2026-12-16T22:50:14Z session=walk-r13-poc-5 target=pilot -->
- [x] 1. Run E5 sharp identification locally at pilot scale. `@notebook Notebooks/e5.ipynb`
- [x] 2. Run E6 nested disclosure and re-encoding locally at pilot scale. `@notebook Notebooks/e6.ipynb`
- [x] 3. Run E7 reporting coverage and forecast non-inferiority locally at pilot scale. `@notebook Notebooks/e7.ipynb`
- [x] 4. Run E8 linked accounting and the training intervention locally at pilot scale. `@notebook Notebooks/e8.ipynb`
- [x] 5. Run E9 Colombian monthly jury benchmark locally at pilot scale. `@notebook Notebooks/e9.ipynb`
<!-- /position -->

























