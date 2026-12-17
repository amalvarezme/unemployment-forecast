"""Date-block bootstrap and Holm: the statistical units and the multiplicity rule."""

import numpy as np
import pytest

from Unemployment_Forecast import evaluation


def test_bootstrap_resamples_date_blocks():
    n, block, reps = 14, 4, 500
    idx = evaluation.block_indices(n, block, reps, seed=3)
    assert idx.shape == (reps, n)
    # Every row is a concatenation of contiguous circular runs of `block` dates (last one cut).
    wrapped = False
    for row in idx:
        for start in range(0, n, block):
            chunk = row[start:start + block]
            first = chunk[0]
            np.testing.assert_array_equal(chunk, (first + np.arange(len(chunk))) % n)
            wrapped |= bool((chunk[:-1] > chunk[1:]).any()) if len(chunk) > 1 else False
    assert wrapped and idx.min() == 0 and idx.max() == n - 1  # circular: the calendar wraps
    # Defaults of protocol v04: 10000 repetitions, seed 1732, 4-quarter and 12-month blocks.
    assert evaluation.REPETITIONS == 10000 and evaluation.SEED == 1732
    assert (evaluation.BLOCK_QUARTERS, evaluation.BLOCK_MONTHS) == (4, 12)
    np.testing.assert_array_equal(evaluation.block_indices(n, block, 50), evaluation.block_indices(n, block, 50))
    assert not np.array_equal(evaluation.block_indices(n, block, 50), evaluation.block_indices(n, block, 50, seed=1))
    with pytest.raises(ValueError):
        evaluation.block_indices(n, n + 1)
    # Dates are the units: seeds, masks and countries inside a date are averaged before resampling.
    rng = np.random.default_rng(0)
    dates = [f"2023Q{q}" for q in range(1, 5)] + [f"2024Q{q}" for q in range(1, 5)]
    rows = [(d, c, s, m) for d in dates for c in ("AUT", "BEL") for s in (801, 802, 803) for m in range(5)]
    value = rng.normal(size=len(rows))
    out_dates, losses = evaluation.aggregate(*zip(*rows), value)
    assert out_dates == sorted(dates) and len(losses) == len(dates)
    manual = np.mean([value[[i for i, r in enumerate(rows) if r[0] == dates[0] and r[2] == s]].reshape(2, 5).mean(1).mean()
                      for s in (801, 802, 803)])
    assert losses[0] == pytest.approx(manual)
    with pytest.raises(ValueError, match="missing a seed"):
        keep = [i for i, r in enumerate(rows) if not (r[0] == dates[0] and r[2] == 803)]
        evaluation.aggregate(*zip(*[rows[i] for i in keep]), value[keep])
    # Template-equalised sensitivity weights each distinct template once, not by multiplicity.
    dup = [("d", "AUT", 801, m) for m in range(4)]
    template = ["a", "a", "a", "b"]
    assert evaluation.aggregate(*zip(*dup), [0., 0., 0., 4.])[1][0] == pytest.approx(1.0)
    assert evaluation.aggregate(*zip(*dup), [0., 0., 0., 4.], template=template)[1][0] == pytest.approx(2.0)
    # Paired resampling keeps the date together: the mean difference equals the difference of means.
    a, b = rng.normal(size=n), rng.normal(size=n)
    res = evaluation.paired_test(a - b, 0.0, block=block, reps=200, seed=5)
    resampled = (a[idx[:200]] - b[idx[:200]]).mean(1)
    np.testing.assert_allclose(resampled, a[idx[:200]].mean(1) - b[idx[:200]].mean(1))
    assert res["n"] == n and res["blocks"] == 3 and res["reps"] == 200  # 14 // 4 complete blocks
    # Inference: a clear gain is supported, noise is not, and the one-sided bound is below the mean's upper tail.
    gain = -0.1 + 0.01 * rng.normal(size=24)
    tested = evaluation.paired_test(gain, 0.0, reps=2000)
    assert 1 / 2001 <= tested["raw_p"] < 0.01 and tested["upper"] < 0.0  # add-one: never exactly zero
    noise = rng.normal(size=24)
    noisy = evaluation.paired_test(noise, 0.0, reps=2000)
    assert noisy["raw_p"] > 0.05 and noisy["upper"] > noisy["effect"]
    # Non-inferiority margin: a small positive loss below the margin is supported against b = 0.020.
    small = 0.002 + 0.001 * rng.normal(size=24)
    margin = evaluation.paired_test(small, evaluation.MARGIN, reps=2000)
    assert margin["upper"] < evaluation.MARGIN and margin["raw_p"] < 0.01
    # Verdict rules: too few blocks or undefined replicates give no verdict.
    few = evaluation.paired_test(gain[:10], 0.0, reps=500)
    assert few["blocks"] == 2 and evaluation.verdict(few, 0.001)[0] == "inconclusive"
    assert evaluation.verdict(tested, 0.001)[0] == "supported"
    assert evaluation.verdict(dict(tested, undefined_share=.2), 0.001)[0] == "inconclusive"
    bad = evaluation.paired_test(np.full(24, 0.5), 0.02, reps=500)
    assert evaluation.verdict(bad, 1.0)[0] == "not_supported"
    # A rate recomputed from date-level sums in every resample can be undefined; that is counted.
    num, den = np.array([0., 0, 1, 0, 0, 0, 0, 0]), np.array([0., 0, 1, 0, 0, 0, 0, 0])
    rate = lambda ix: num[ix].sum(-1) / np.where(den[ix].sum(-1) > 0, den[ix].sum(-1), np.nan)
    undefined = evaluation.paired_test(np.zeros(8), 0.0, block=2, reps=500, statistic=rate)
    assert 0 < undefined["undefined_share"] < 1 and np.isfinite(undefined["raw_p"])


def test_holm_monotone():
    adjusted, reject = evaluation.holm([0.01, 0.04, 0.03])
    np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06])
    assert reject.tolist() == [True, False, False]
    # Textbook step-down: m=4 gives 4p, 3p, 2p, p with a running maximum.
    adjusted, _ = evaluation.holm([0.005, 0.011, 0.02, 0.04])
    np.testing.assert_allclose(adjusted, [0.02, 0.033, 0.04, 0.04])
    rng = np.random.default_rng(7)
    for _ in range(200):
        p = rng.uniform(size=rng.integers(1, 9))
        adj, rej = evaluation.holm(p)
        order = np.argsort(p, kind="stable")
        assert (adj >= p - 1e-15).all() and (adj <= 1).all()
        assert (np.diff(adj[order]) >= -1e-15).all()                  # monotone in rank
        assert adj[order[0]] == pytest.approx(min(1.0, len(p) * p[order[0]]))  # Bonferroni at the top
        assert (adj <= np.minimum(1, len(p) * p) + 1e-15).all()       # never worse than Bonferroni
        assert (rej == (adj <= evaluation.ALPHA)).all()
    # Within one family: all four H6 endpoints are adjusted together; supplementary uses BH apart.
    tests = {name: evaluation.paired_test(-0.1 + 0.01 * rng.normal(size=24), 0.0, reps=500)
             for name in ("H6-risk-GRU", "H6-risk-attention", "H6-MAE-GRU", "H6-MAE-attention")}
    rows = evaluation.family(tests)
    assert [r["comparison"] for r in rows] == list(tests) and all(r["correction"] == "Holm" for r in rows)
    assert all(r["adjusted_p"] >= r["raw_p"] for r in rows)
    bh = evaluation.benjamini_hochberg([0.01, 0.04, 0.03, 0.2])
    np.testing.assert_allclose(bh, [0.04, 0.0533333333, 0.0533333333, 0.2])
    assert (bh <= evaluation.holm([0.01, 0.04, 0.03, 0.2])[0] + 1e-12).all()


def test_fewer_than_six_complete_primary_blocks_counts_only_complete_blocks():
    """v04 Inference: "fewer than six complete primary blocks" make the verdict inconclusive; a partial
    trailing block is not a complete block."""
    gain = -0.1 + 0.01 * np.random.default_rng(3).normal(size=24)
    assert evaluation.paired_test(gain, 0.0, reps=500)["blocks"] == 6
    short = evaluation.paired_test(gain[:23], 0.0, reps=500)
    assert short["blocks"] == 5
    label, reason = evaluation.verdict(short, 0.001)
    assert label == "inconclusive" and "complete blocks (5)" in reason
