"""Reduce the five proof-of-concept records into one pilot summary, never a confirmatory claim."""
from __future__ import annotations

from Unemployment_Forecast import (accounting, baselines, bottleneck, cayley, encoders, evaluation,
                                   joint, monthly, oracle, refinement, releases, retraction)

EXPERIMENTS = ("e5", "e6", "e7", "e8", "e9")
#: The method module each experiment exercises; the arms call these, they never re-implement them.
MODULES = dict(e5=(bottleneck, oracle), e6=(cayley, refinement, joint, encoders),
               e7=(joint, baselines, retraction, evaluation, releases),
               e8=(accounting, joint, evaluation), e9=(monthly, baselines, accounting, evaluation))


def reduce(records, claim="descriptive: proof of concept on development data only"):
    """`records` maps experiment name to its summary.json content; absent ones stay absent.

    The scale is the one the records report (`pilot` when none carries a label, as
    the first pilot records did); records run at different scales read `mixed`.
    """
    labels = {r["scale"] for r in records.values() if "scale" in r}
    scale = labels.pop() if len(labels) == 1 else ("mixed" if labels else "pilot")
    missing = [name for name in EXPERIMENTS if name not in records]
    gates = {name: records[name].get("gate") for name in records if "gate" in records[name]}
    verdicts = {}
    for name in ("e7", "e8", "e9"):
        verdicts.update(records.get(name, {}).get("verdicts", {}))
    def numbers(summary):
        flat = {}
        for k, v in sorted(summary.items()):
            if k in ("reps", "seed"):
                continue
            if isinstance(v, dict):
                flat.update({f"{k}.{a}": b for a, b in sorted(v.items())
                             if isinstance(b, (int, float)) and not isinstance(b, bool)})
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                flat[k] = v
        return flat

    measures = {name: numbers(records[name]) for name in sorted(records)}
    return dict(scale=scale, experiments=sorted(records), missing=missing, gates=gates, measures=measures,
                gates_failed=sorted(name for name, ok in gates.items() if ok is False),
                verdicts=verdicts, claim=claim)
