"""Date-block inference of the forecast and stability contrasts (Eq. 8).

Aggregation follows the protocol: losses are averaged within a target date
first (over masks with their template multiplicity, then countries with equal
weight, then seeds with equal weight), so that *date blocks*, not seeds, masks
or countries within a date, are the resampling units. The test is a paired
centred circular moving-block bootstrap with one-sided upper bounds; Holm
controls multiplicity within a declared family.

Ported in part from `datasets/ia-hln-v4/experiment.py` (`aggregate`, `assess`).
The inferential plan is new: add-one lower-tail p-values on the centred
resample, upper bound `D - q_0.05(e)`, doubled-block sensitivity and the
inconclusive rules for undefined replicates and too few blocks.

Protocol v04 fixes 10000 repetitions and resampling seed 1732 for the
historical screen; proposal r13 Eq. 8 says 5000 draws. The count is a
parameter whose default is the protocol's.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

__provenance__ = {
    "revision": "research-concept-hamiltonian-informed-neural-forecasting-of-unemployment-r13.md",
    "sections": ["Data and evaluation"],
    "equations": ["8"],
    "invariants": ["bootstrap_resamples_date_blocks", "holm_monotone"],
}

REPETITIONS = 10000          # protocol v04 (proposal Eq. 8 text: 5000)
SEED = 1732
BLOCK_QUARTERS = 4
BLOCK_MONTHS = 12
ALPHA = 0.05
MARGIN = 0.020               # percentage points
MIN_BLOCKS = 6               # fewer complete primary blocks: inconclusive
MAX_UNDEFINED = 0.05         # more undefined replicates: inconclusive


def aggregate(date, country, seed, mask, value, template=None):
    """Loss per target date: masks, then countries, then seeds, each equally weighted.

    Arguments are parallel sequences, one entry per fitted decision. `mask`
    repeats with the template's multiplicity, so the plain mean over masks is
    the multiplicity-weighted one; pass `template` (a distinct-template id per
    mask) for the equally weighted distinct-template sensitivity. Returns
    (sorted dates, losses). A statistic never mixes two axes silently: every
    (date, country, seed) cell must be present for every seed it appears in.
    """
    cells = defaultdict(list)
    for i, (d, c, s) in enumerate(zip(date, country, seed)):
        cells[d, c, s].append(i)
    values = np.asarray(value, dtype=float)
    reduced = {}
    for key, rows in cells.items():
        if template is None:
            reduced[key] = values[rows].mean()
        else:
            by_template = defaultdict(list)
            for r in rows:
                by_template[template[r]].append(values[r])
            reduced[key] = np.mean([np.mean(v) for v in by_template.values()])
    per_date = defaultdict(lambda: defaultdict(list))
    for (d, c, s), v in reduced.items():
        per_date[d][s].append((c, v))
    seeds = sorted({s for d in per_date.values() for s in d})
    out = []
    for d in sorted(per_date):
        if set(per_date[d]) != set(seeds):
            raise ValueError(f"date {d!r} is missing a seed: refusing to pool unequal units")
        out.append(np.mean([np.mean([v for _, v in per_date[d][s]]) for s in seeds]))
    return sorted(per_date), np.asarray(out)


def block_indices(n, block, reps=REPETITIONS, seed=SEED):
    """Circular moving-block resample of `n` ordered dates: indices [reps, n].

    Each row concatenates contiguous runs of `block` dates (wrapping around the
    calendar) and is cut at `n`. A date's whole vector travels together; no
    other axis can be resampled through these indices.
    """
    if not 1 <= block <= n:
        raise ValueError("block length must lie in [1, n]")
    rng = np.random.default_rng(seed)
    count = -(-n // block)
    starts = rng.integers(n, size=(reps, count))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]


def paired_test(difference, boundary=0.0, *, block=BLOCK_QUARTERS, reps=REPETITIONS, seed=SEED,
                alpha=ALPHA, statistic=None):
    """One-sided test of the null `D >= boundary` by the paired centred block bootstrap.

    `difference` holds the paired difference per ordered date (favourable when
    smaller). With `statistic(index_matrix)` instead, the resampled statistic
    is recomputed from date-level sums in every resample (rates). The centred
    resample is `e = D* - D`; the lower-tail p-value is the add-one fraction of
    `e <= D - boundary`, and the upper bound is `D - q_0.05(e)`.
    """
    difference = np.asarray(difference, dtype=float)
    n = len(difference)
    block = min(block, n)          # a calendar shorter than one block is one block (verdict: inconclusive)
    idx = block_indices(n, block, reps, seed)
    if statistic is None:
        observed = float(difference.mean())
        resampled = difference[idx].mean(axis=1)
    else:
        observed, resampled = statistic(np.arange(n)[None])[0], statistic(idx)
    defined = np.isfinite(resampled)
    undefined = float(1 - defined.mean())
    e = resampled[defined] - observed
    p = (1 + np.sum(e <= observed - boundary)) / (len(e) + 1)
    # v04 "fewer than six complete primary blocks": a partial trailing block is not complete.
    return dict(n=n, blocks=n // block, block=block, reps=reps, seed=seed, effect=observed,
                raw_p=float(p), upper=float(observed - np.quantile(e, alpha)),
                lower_basic=float(observed - np.quantile(e, 1 - alpha / 2)),
                upper_basic=float(observed - np.quantile(e, alpha / 2)),
                undefined_share=undefined, boundary=boundary, alpha=alpha)


def holm(pvalues, alpha=ALPHA):
    """Holm step-down adjusted p-values (monotone, never below the raw value) and rejections."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p, kind="stable")
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted, adjusted <= alpha


def benjamini_hochberg(pvalues):
    """BH-adjusted p-values for supplementary comparisons, reported separately."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(-p, kind="stable")
    m, adjusted, running = len(p), np.empty(len(p)), 1.0
    for rank, i in enumerate(order):
        running = min(running, p[i] * m / (m - rank))
        adjusted[i] = running
    return adjusted


def verdict(test, adjusted_p):
    """supported, not_supported or inconclusive, with the reason; never a bare label.

    Fewer than the floor of complete blocks, or more undefined replicates than
    allowed, give no verdict. A decisive adverse bound (the whole basic
    interval at or beyond the boundary) refutes; otherwise crossing the
    boundary is inconclusive.
    """
    if test["blocks"] < MIN_BLOCKS:
        return "inconclusive", f"fewer than {MIN_BLOCKS} complete blocks ({test['blocks']})"
    if test["undefined_share"] > MAX_UNDEFINED:
        return "inconclusive", f"{test['undefined_share']:.1%} undefined replicates"
    if adjusted_p <= test["alpha"] and test["upper"] < test["boundary"]:
        return "supported", "Holm-adjusted rejection with the upper bound below the boundary"
    if test["lower_basic"] >= test["boundary"]:
        return "not_supported", "decisive adverse bound"
    return "inconclusive", "the interval crosses the decision boundary"


def family(tests, alpha=ALPHA):
    """Holm over one declared family of `paired_test` results; adds adjusted p and verdict."""
    names = list(tests)
    adjusted, reject = holm([tests[n]["raw_p"] for n in names], alpha)
    rows = []
    for name, adj, ok in zip(names, adjusted, reject):
        label, reason = verdict(tests[name], adj)
        rows.append(dict(comparison=name, test="paired centred circular block bootstrap",
                         statistic=tests[name]["effect"], raw_p=tests[name]["raw_p"],
                         adjusted_p=float(adj), correction="Holm", effect=tests[name]["effect"],
                         ci_lower=tests[name]["lower_basic"], ci_upper=tests[name]["upper_basic"],
                         upper_one_sided=tests[name]["upper"], n=tests[name]["n"], alpha=alpha,
                         verdict=label, reason=reason, rejected=bool(ok)))
    return rows
