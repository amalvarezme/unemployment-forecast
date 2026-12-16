"""Matched-quota retraction counts of the stability comparison (Eq. 8, H6).

Ported from `datasets/ia-hln-v4/revision.py` (`compare`: equal quotas of
issued corrections, ranked by absolute size, counting reversals and erasures
after re-encoding) and `datasets/ia-hln-v3/selective.py` (post-hoc policy
comparison from saved scores), with the tie rule and the unresolved-outcome
bounds that protocol v04 adds.

Within each target date, encoder and seed the nonzero corrections of both
versions are ranked by absolute size *before unmasking*: neither the effect of
the complete table nor any label enters the ranking. Both versions are then
evaluated at the smaller of the two counts, ties broken by ISO code and then
mask identifier. A date on which either version is silent contributes zero
numerator and zero denominator, never a zero-risk observation.
"""

from __future__ import annotations

import math

__provenance__ = {
    "revision": "research-concept-hamiltonian-informed-neural-forecasting-of-unemployment-r13.md",
    "sections": ["Data and evaluation"],
    "equations": ["8"],
    "invariants": ["matched_counts_equal", "ties_broken_by_iso_then_mask"],
}

EPS = 1e-9


def issued(rows):
    """The nonzero corrections of one version, as (iso, mask, correction, effect) rows."""
    return [r for r in rows if abs(r[2]) > EPS]


def rank(rows):
    """Frozen order: larger absolute correction first, then ISO code, then mask identifier."""
    return sorted(issued(rows), key=lambda r: (-abs(r[2]), r[0], r[1]))


def outcome(correction, effect):
    """'flip', 'erased', 'kept' or 'unknown' for one issued correction.

    `effect` is the re-encoded correction at the complete table, or None / NaN
    when the table is unobserved. A strict correction becoming zero is an erasure.
    """
    if effect is None or (isinstance(effect, float) and math.isnan(effect)):
        return "unknown"
    if abs(effect) <= EPS:
        return "erased"
    return "flip" if correction * effect < 0 else "kept"


def tally(rows):
    counts = dict(flip=0, erased=0, kept=0, unknown=0)
    for _, _, correction, effect in rows:
        counts[outcome(correction, effect)] += 1
    return counts


def quota(old, new):
    """The matched count: the smaller number of issued corrections."""
    return min(len(issued(old)), len(issued(new)))


def compare(old, new):
    """Evaluate both versions at one equal quota.

    Returns the quota, each side's issued count and outcome counts at the
    quota, and the favourable / adverse retraction bounds for unknown outcomes.
    """
    k = quota(old, new)
    result = dict(quota=k)
    for label, rows in (("old", old), ("new", new)):
        chosen = rank(rows)[:k]
        counts = tally(chosen)
        result[label + "_issued"] = len(issued(rows))
        result[label + "_flip"] = counts["flip"]
        result[label + "_erased"] = counts["erased"]
        result[label + "_unknown"] = counts["unknown"]
        result[label + "_retracted_low"] = counts["flip"] + counts["erased"]
        result[label + "_retracted_high"] = counts["flip"] + counts["erased"] + counts["unknown"]
        result[label + "_selection"] = [(r[0], r[1]) for r in chosen]
    return result


def pooled_difference(groups):
    """Matched retraction rate difference, new minus old, pooled from sums.

    `groups` is an iterable of `compare` results (dates and seeds within one
    encoder). The adverse assignment is used for the proposed version (unknown
    counts as retracted) and the favourable one for its comparator (unknown
    counts as kept), per the protocol's positive-claim rule. Returns
    (difference, new rate, old rate, matched total); None when nothing is
    matched, which is undefined and never zero risk.
    """
    groups = list(groups)
    total = sum(g["quota"] for g in groups)
    if total == 0:
        return None
    new = sum(g["new_retracted_high"] for g in groups) / total
    old = sum(g["old_retracted_low"] for g in groups) / total
    return new - old, new, old, total


# ---------------------------------------------------------------- v3 saved-score policy check
def policies(rows):
    """Equal-count policy comparison from saved scores (selective.py).

    Each row is (midpoint, width, truth shift, applied, wrong sign). Both
    policies issue as many corrections as v3 did; ranks use the score and never
    the future label.
    """
    k = sum(x[3] for x in rows)

    def errors(key):
        selected = sorted(rows, key=key)[:k]
        return sum(m * s <= 0 for m, w, s, applied, wrong in selected)

    return dict(eligible=len(rows), issued=k, v3_wrong=sum(x[4] for x in rows if x[3]),
                largest_wrong=errors(lambda r: -abs(r[0])),
                narrowest_wrong=errors(lambda r: r[1]))
