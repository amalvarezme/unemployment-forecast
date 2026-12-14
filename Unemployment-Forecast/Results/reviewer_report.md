# Phase 4 and E4 | Pre-launch review

Review: 927bfef; correction: c219aeb.

## Major — optimization

temporal_scores.py:234-235,261-264 and phase4_stats.py:191-207. Incremental scoring was compared to amortized fitting on the Colombian Pareto frontier.

**Correction.** Retain incremental rows for disclosure but exclude them as both candidates and rivals. Record the cost basis.

## Major — statistical reporting

phase4.py:127-138, phase4_stats.py:309-317. The optimized development block had seven active-port hybrid breaches not exposed in the aggregate.

**Correction.** Export system_screens per block, system, port, lead, rule and comparator. Keep silence and unmatched reports. Replayed all seven on the archived development example.

## Minor — statistical reporting

phase4_sim_scores.py:170-195. Zero-width cells for a single deterministic path can appear as low-low.

**Correction.** Label cells containing degeneracy explicitly and preserve both counts; do not interpret a zero spread as calibrated confidence.

## Limits

No production run. Interpret timing as projected compute, not demonstrated speedup or model quality. No remote host measured. v01 review is preserved in the original worktree and in the base commit 303cac6.
