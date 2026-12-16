"""Render the proof-of-concept records and state what they can and cannot settle."""
from __future__ import annotations

from IPython.display import Markdown, display


def objective():
    return ("Check that each local proof of concept (E5 to E9) runs on the frozen development data, that the "
            "hard gates hold (oracle agreement, nesting, exact accounting) and report the paired bounds. "
            "Aim for an endpoint discrepancy of at most 1e-9 pp, zero non-nested ranges, zero accounting violations for "
            "the exact arm and an upper bound below the 0.020 pp margin; lower is better for every error and violation. "
            "A pilot cannot settle a hypothesis.")


def render(record):
    rows = [(name, "pass" if ok else "FAIL") for name, ok in sorted(record.get("gates", {}).items())]
    rows += [(name, label) for name, label in sorted(record.get("verdicts", {}).items())]
    display(Markdown("| Item | Result |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in rows)))


def conclusions(record):
    failed = record.get("gates_failed", [])
    missing = record.get("missing", [])
    status = ("A hard gate failed: " + ", ".join(failed)) if failed else "Every reported gate holds"
    absent = (" Not run: " + ", ".join(missing) + ".") if missing else ""
    counts = {}
    for label in record.get("verdicts", {}).values():
        counts[label] = counts.get(label, 0) + 1
    tally = ", ".join(f"{n} {label}" for label, n in sorted(counts.items())) or "no verdict"
    run = len(record.get("experiments", []))
    measures = record.get("measures") or {record.get("experiment", "record"): record}
    measured = "; ".join(
        f"{name}: " + ", ".join(f"{k}={v:.6g}" for k, v in sorted(values.items())
                                if isinstance(v, (int, float)) and not isinstance(v, bool)
                                and k not in ("reps", "seed"))
        for name, values in sorted(measures.items()))
    return {"support": f"{status}.{absent} {run} experiments reported; {tally}. Measured: {measured}. "
                       "Development data only; no prospective claim."}


def conclusion(record):
    return conclusions(record)["support"]
