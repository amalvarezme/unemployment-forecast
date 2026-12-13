# Agreed

## Ladder
- [x] Complete E2 and E3 under v01; use local execution only and require the complete conservative estimate to be below seven hours before launching all experiments. `test_strict_limit_and_no_partial_launch`
- [x] Use runner.py --e1 for forecasting, --e2 for simulation.py and attribution.py, --e3 for selection.py and evaluation.py and --all-local to coordinate them. Share E2 primary fits across the 20 blocks with E3 and freeze calibration before testing. `test_dev_pipeline_rehearses_in_isolation`
- [ ] Implement the approved five-lead Phase 4 and E4 mapping in the isolated v03 worktree. Preserve the original campaign and estimate test runtime without launching the full study. `test_phase4_profile_isolated`

<!-- position revision=experiments-retrospective-unemployment-forecasting-and-selective-shapley-v01.md sha256=fe9e8b955e78ebb83e6489654737e0378bb4a1fa51fed6e75735266aa021b077 derivedAt=2026-12-13T17:33:05Z session=01a26fa4-7e40-7112-beb5-2a650c00cb3e target=pilot documents=W3sibGFiZWwiOiJwcm9wb3NhbCIsInJldmlzaW9uIjoicmVzZWFyY2gtY29uY2VwdC1oYW1pbHRvbmlhbi1pbmZvcm1lZC1uZXVyYWwtZm9yZWNhc3Rpbmctb2YtdW5lbXBsb3ltZW50LXIwOC5tZCIsInJldmlzaW9uU2hhMjU2IjoiNjhhNDc0M2JmMjA0Y2Y5NmYzNzM5M2RiZmNhN2M4NjI5ODZmYzU0ZjBmZTExMDkwNzFlZjM5MmFiYmFhNjIwYyJ9XQ== -->
- [x] 1. Verify the optimized local E1 rehearsal against the approved pilot tables. `@notebook Notebooks/probe.ipynb`
<!-- /position -->


