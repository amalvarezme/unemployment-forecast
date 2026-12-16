# Agreed

## Ladder
- [x] Bind the local Unemployment-Forecast pilot to proposal r08 and protocol v01 E1: native-period data, pH and matched A/additive B, rolling forecasts, Shapley sensitivity, MASE, MAE, CRPS, inference and resumable parallel execution. Rehearsal only. `test_resume_and_reject_corruption`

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
- [x] baselines: seasonal persistence, OLS, regression with SARIMA errors (statsmodels, new dependency) and the v3 comparator; invariant baseline_uses_origin_information_only. `test_baseline_uses_origin_information_only`
- [ ] Benchmark rewritten with one arm and one local pilot step per experiment E5–E9; synthetic fixtures from datasets/ph-forecast-toy-poc.

<!-- position revision=research-concept-hamiltonian-informed-neural-forecasting-of-unemployment-r08.md sha256=68a4743bf204cf96f37393dbfca7c862986fc54f0fe1109071ef392abbaa620c derivedAt=2026-12-13T16:08:01Z session=01a26fa4-7e40-7112-beb5-2a650c00cb3e target=pilot -->
- [x] 1. Rehearse the reduced E1 comparison locally. `@notebook Notebooks/probe.ipynb`
<!-- /position -->



