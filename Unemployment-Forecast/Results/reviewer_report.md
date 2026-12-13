# E1–E3 implementation review

Scope: local CPU implementation at 54dd308, protocol v01 and proposal r08.
The worktree is separate from the approved pilot. No production data was
drawn for this review.

## Findings and corrections

| Severity | Evidence at review | Disposition |
| --- | --- | --- |
| Blocker | evaluation.py:168–178 and synthetic.py:185–197: averaging twenty one-in-ten risks in floating point can exceed 0.10. | Exact count fractions for inclusive decisions, including undefined denominators. Regression checks cover the boundary and a breach. |
| Major | benchmark.py:129–158: dependence assessment was accessible only in code. | Explicit post-run adjudication with archived rationale, evidence hash, H1 contrasts and confidence set. No automatic acceptance. |
| Major | synthetic.py:79–85 and runner.py:398–429: missing paths and record-only figures. | Capture both endpoint coalitions at all 24 substeps, render from local evidence only. |
| Major | Package declarations: only the pilot was visible. | Local sequence, managed joint rehearsal and separate archive route for full results. |
| Minor | runner.py:417–429: SD pooled across seeds and dates. | Added grouped seed histories per origin and arm. |
| Minor | runner.py:237–241,440–470: insufficient revision and timing stamps. | Exact r08/v01 document hashes and refreshed timing with coordinator hash. |

The first review exercised 46 passing tests. After the fixes, 50 passed.
A fresh sweep of 200 independent development configurations across the
three synthetic arms found no numerical defect above the protocol limit.
This is finite evidence, not a proof of global stability. CPU-only placement
is deliberate. No GPU speedup is assumed. Timing is not a hypothesis test.
