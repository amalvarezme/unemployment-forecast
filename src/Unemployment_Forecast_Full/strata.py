"""The development (D) strata of protocol v04, each reported separately, and the exclusion log.

v04 "Timing and feasibility": "In D score all 240 linked primary windows, 59
later windows, five genuine partial windows and 24 monthly windows, reporting
each stratum separately. For statistically eligible linked B2 comparisons use
the 220 common primary windows from 2023 Q2 through 2025 Q4."

The counts are measured, never asserted: the windows come from
`releases.windows`, and the B2 set is the balanced set of primary dates at which
every peer has at least eight quarters in its current continuous segment before
the origin (v04 E8: "at least eight preceding quarters in the current continuous
segment. Exclude the first short date for all peers from its balanced D
comparison"). On the frozen extract this rule leaves 2023 Q1 out (19 of 20 peers
are short) and yields 220 windows from 2023 Q2. The same eight-quarter condition
marks the natural windows that meet the minimum history.

Every case of the D calendar that enters no stratum is logged with its source
file, calendar key, information set and reason (v04 "Report sequence").
"""
from __future__ import annotations

import csv
import gzip
from collections import defaultdict
from pathlib import Path

from Unemployment_Forecast import baselines, monthly, releases
from Unemployment_Forecast_Benchmark.experiments import _linked_series

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v04.md",
    "sections": ["E7", "E8", "E9"],
    "experiments": ["E7", "E8", "E9"],
    "invariants": ["strata_are_disjoint_and_counted", "b2_requires_every_peer_eligible",
                   "excluded_cases_carry_a_reason"],
}

#: Quarters required in the current continuous segment before the origin (v04 E8).
MIN_SEGMENT = 8
#: The D calendar of the linked evaluation: primary 2023-25 plus the later 2026 Q1-Q3 dates.
CALENDAR = (releases.SPLITS["test"][0], releases.SPLITS["later"][1])
LINKED = ("primary", "b2", "later", "natural", "natural_min_history")


def quarter_label(q):
    return f"{q // 4}-Q{q % 4 + 1}"


def _source_keys(source):
    """Every (country, quarter) the extract carries in scope, whatever the loader kept."""
    keys = set()
    with gzip.open(Path(source), "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if tuple(row[k] for k in ("provider", "frequency", "adjustment", "unit", "age")) != releases.SCOPE:
                continue
            year, quarter = row["period"].split("-Q")
            keys.add((row["country"], int(year) * 4 + int(quarter) - 1))
    return keys


def segment_length(clean, country, origin):
    """Quarters in the current continuous segment of complete tables up to `origin`."""
    segments, _ = baselines.history_segments(_linked_series(clean, country), origin)
    return len(segments[-1]) if segments else 0


def _information(clean, partial, country, q):
    history = sum((country, lag) in clean for lag in range(q - 4, q - 1))
    previous = ("complete" if (country, q - 1) in clean else
                "genuine partial" if (country, q - 1) in partial else "absent or flagged")
    target = "complete" if (country, q) in clean else "not complete"
    return (f"history {quarter_label(q - 4)}..{quarter_label(q - 2)}: {history}/3 complete; "
            f"disclosed {quarter_label(q - 1)}: {previous}; target {quarter_label(q)}: {target}")


def _reason(clean, partial, country, q):
    if (country, q) not in clean:
        return "target table is not complete (a genuine partial or flagged release is never a target)"
    missing = [quarter_label(lag) for lag in range(q - 4, q - 1) if (country, lag) not in clean]
    if missing:
        return "complete history q-4 to q-2 is missing: " + ", ".join(missing)
    if country not in releases.PEERS:
        return "outside the frozen 20-country cohort (future availability never reselects peers)"
    return "disclosed release q-1 is neither complete nor a genuine partial release"


def linked(clean, partial, source=None):
    """Linked D strata, their counts and the exclusion log rows."""
    source = Path(source or releases.SOURCE)
    parts = releases.windows(clean, partial)
    first, end = CALENDAR
    out = {"primary": sorted(parts["test"]), "later": sorted(parts["later"]),
           "natural": sorted(parts["natural"])}
    included = set(out["primary"]) | set(out["later"]) | set(out["natural"])
    excluded = []
    for country, q in sorted(_source_keys(source)):
        if first <= q < end and (country, q) not in included:
            excluded.append(dict(source=source.name, calendar_key=f"{country} {quarter_label(q)}",
                                 information_set=_information(clean, partial, country, q),
                                 reason=_reason(clean, partial, country, q), stratum="linked"))
    by_date = defaultdict(list)
    for country, q in out["primary"]:
        by_date[q].append((country, segment_length(clean, country, q - 1)))
    b2 = []
    for q, rows in sorted(by_date.items()):
        short = [(c, n) for c, n in rows if n < MIN_SEGMENT]
        if not short:
            b2 += [(c, q) for c, _ in rows]
            continue
        shortest = min(n for _, n in short)
        for country, n in rows:
            excluded.append(dict(
                source=source.name, calendar_key=f"{country} {quarter_label(q)}",
                information_set=f"current segment before the origin: {n} quarters",
                reason=(f"first short date: fewer than {MIN_SEGMENT} quarters in the current continuous segment "
                        f"for {len(short)} of {len(rows)} peers (shortest {shortest}); dropped for all peers"),
                stratum="b2"))
    out["b2"] = b2
    out["natural_min_history"] = [k for k in out["natural"] if segment_length(clean, k[0], k[1] - 1) >= MIN_SEGMENT]
    out["counts"] = {k: len(out[k]) for k in LINKED}
    out["excluded"] = excluded
    return out


def national(z, source="monthly_raw/manifest.json"):
    """The monthly D stratum (development test months) and its exclusion log rows."""
    first, last = monthly.SPLITS["test"]
    months, excluded = [], []
    for m in range(first * 12, (last + 1) * 12):
        if monthly.eligible(z, m):
            months.append(m)
            continue
        if m not in z:
            reason = "month absent from the snapshot (absent, never zero)"
        elif z[m][1]:
            reason = "break flag: the history resets at this month"
        else:
            reason = f"fewer than {monthly.HISTORY} uninterrupted prior months"
        excluded.append(dict(source=str(source), calendar_key=monthly.month_label(m),
                             information_set=f"prior months present: "
                                             f"{sum(k in z for k in range(m - monthly.HISTORY, m))}/{monthly.HISTORY}",
                             reason=reason, stratum="monthly"))
    return {"monthly": months, "counts": {"monthly": len(months)}, "excluded": excluded}


def record(out, *strata):
    """Write `tables/strata.json` (counts and keys) and `tables/exclusions.json` under `out`."""
    from Unemployment_Forecast_Benchmark.experiments import publish

    counts, keys, excluded = {}, {}, []
    for part in strata:
        counts.update(part["counts"])
        keys.update({k: [list(x) if isinstance(x, tuple) else x for x in v]
                     for k, v in part.items() if k not in ("counts", "excluded")})
        excluded += part["excluded"]
    publish(Path(out) / "tables/strata.json", dict(counts=counts, keys=keys))
    publish(Path(out) / "tables/exclusions.json", excluded)
    return counts
