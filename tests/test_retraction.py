"""Matched-quota retraction counts: equal quotas and a frozen tie rule (H6)."""

import random

import pytest

from Unemployment_Forecast import retraction


def rows(*items):
    return [(iso, mask, c, e) for iso, mask, c, e in items]


def test_matched_counts_equal():
    # v3 issues four corrections, v4 issues two: both are evaluated at the smaller count.
    old = rows(("AUT", 1, .9, -.5), ("BEL", 1, .8, 0.0), ("CZE", 1, .7, .6), ("DEU", 1, .1, .1))
    new = rows(("AUT", 1, .5, .4), ("BEL", 1, -.3, -.2), ("CZE", 1, 0., 0.))
    result = retraction.compare(old, new)
    assert result["quota"] == 2 == len(result["old_selection"]) == len(result["new_selection"])
    assert (result["old_issued"], result["new_issued"]) == (4, 2)
    # The two largest old corrections are a reversal and an erasure; neither new one is retracted.
    assert (result["old_flip"], result["old_erased"]) == (1, 1)
    assert (result["new_flip"], result["new_erased"]) == (0, 0)
    assert result["old_selection"] == [("AUT", 1), ("BEL", 1)]
    # A smaller issuer cannot lower the denominator: a silent date matches nothing and counts nothing.
    silent = retraction.compare(old, rows(("AUT", 1, 0., 0.)))
    assert silent["quota"] == 0 and silent["old_selection"] == []
    assert retraction.pooled_difference([silent]) is None
    # Pooling adds numerators and denominators; the quota never changes with the future label.
    other = retraction.compare(rows(("AUT", 1, .9, .5)), rows(("AUT", 1, .2, -.4)))
    pooled = retraction.pooled_difference([result, other])
    assert pooled[3] == 3
    assert pooled[0] == pytest.approx(pooled[1] - pooled[2])
    assert pooled[2] == pytest.approx(2 / 3) and pooled[1] == pytest.approx(1 / 3)
    swapped = retraction.compare(rows(*[(i, m, c, 7.) for i, m, c, _ in old]), new)
    assert swapped["quota"] == result["quota"]
    # Unknown outcomes: adverse for the proposed version, favourable for the comparator.
    unknown = retraction.compare(rows(("AUT", 1, .9, None), ("BEL", 1, .8, .5)),
                                 rows(("AUT", 1, .9, None), ("BEL", 1, .8, .5)))
    assert (unknown["old_retracted_low"], unknown["old_retracted_high"]) == (0, 1)
    assert retraction.pooled_difference([unknown])[0] == pytest.approx(.5 - 0.)
    # Selective policy check on saved scores (v3 post-hoc): equal count and score, not future label.
    scores = [(1., .1, .95, True, False), (-2., 5., .3, False, False), (-.01, .03, .003, False, False)]
    policy = retraction.policies(scores)
    assert (policy["issued"], policy["eligible"], policy["v3_wrong"]) == (1, 3, 0)
    assert (policy["largest_wrong"], policy["narrowest_wrong"]) == (1, 1)


def test_ties_broken_by_iso_then_mask():
    # Equal absolute size: ISO code first, then mask; sign is irrelevant to rank.
    tied = rows(("DEU", 2, .5, .5), ("AUT", 9, -.5, -.5), ("AUT", 3, .5, .5), ("CZE", 1, .5, .5), ("BEL", 1, .9, .9))
    assert [(r[0], r[1]) for r in retraction.rank(tied)] == [
        ("BEL", 1), ("AUT", 3), ("AUT", 9), ("CZE", 1), ("DEU", 2)]
    # The selection is invariant to input order and never reads the unmasked effect.
    chosen = retraction.compare(tied, tied[:3])["old_selection"]
    assert chosen == [("BEL", 1), ("AUT", 3), ("AUT", 9)]
    rng = random.Random(0)
    for _ in range(20):
        shuffled = tied[:]
        rng.shuffle(shuffled)
        assert retraction.compare(shuffled, tied[:3])["old_selection"] == chosen
        flipped = [(i, m, c, -e if rng.random() < .5 else None) for i, m, c, e in shuffled]
        assert retraction.compare(flipped, tied[:3])["old_selection"] == chosen
    # A zero correction is not issued; masks compare numerically within an ISO code.
    assert retraction.rank(rows(("AUT", 10, .5, .1), ("AUT", 2, .5, .1), ("AUT", 1, 0., 0.))) == [
        ("AUT", 2, .5, .1), ("AUT", 10, .5, .1)]
