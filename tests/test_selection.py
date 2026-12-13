import numpy as np
import pytest

from Unemployment_Forecast import selection as sel, evaluation


def test_calibration_screen_and_null_exclusion():
    assert len(set(sel.GRID)) == 60
    x = np.ones((6, 4, 4, 3))
    truth = np.ones((4, 4, 3))
    truth[:, 3] = 0.
    data = dict(values=x, truth=truth, fine=np.zeros_like(truth))
    rules = sel.calibrate([data]*12)
    assert tuple(rules["pooled"]["rule"]) == (6, 6, .4)
    assert rules["pooled"]["issued"] == 12*4*3*3
    assert rules["null"]["rule"] is None
    data["fine"][:1] = 1
    assert sel.calibrate([data]*12)["port1"]["rule"] is None
    assert sel.guard(np.array([0, 1]), np.array([10, 10])) == pytest.approx(.05 + 1.645*.05)


def test_masked_matching_and_silence():
    values = np.array([[.5, .5, .8], [.5, .5, .8]])
    eligible = np.array([[True, True, False], [True, True, False]])
    matched, issued = sel.match(values, eligible, 2)
    assert issued.tolist() == [[True, True, False], [False, False, False]]
    counts = sel.tally(eligible, matched, np.array([[-1., 0., 0.], [0., 0., 0.]]), issued)
    assert counts["opposite"] == counts["near_zero"] == 1
    assert counts["risk"] == 1 and counts["eligible"] == 4
    silent = sel.tally(eligible, np.zeros_like(values), values)
    assert silent["risk"] is None and silent["recovery"] == 0


def test_block_tests_keep_ties_and_family_slots():
    effects = [1.]*19+[0.]
    result = evaluation.sign_family({"H2": effects, **{k: [None]*20 for k in sel.GROUPS}})
    h2 = result[0]
    assert h2["ties"] == [19] and h2["p_value"] == 2**-19
    assert h2["p_adjusted"] == 10*2**-19
    assert h2["ci_low"] == h2["effect_size"] == 1.
    assert len(result) == 10 and result[-1]["p_value"] is None
    assert evaluation.sign_family({k: [0.]*20 for k in ["H2", *sel.GROUPS]})[0]["p_value"] is None


def test_full_decision_requires_supported_groups():
    from Unemployment_Forecast_Benchmark.synthetic import _verdict
    row = dict(comparison="port2_h1", p_adjusted=.01, effect_size=.1, ci_low=.01)
    metrics = {key: {"estimate": .1} for key in ("risk", "recovery", "coverage")}
    assert _verdict(row, metrics) == "supported"
    metrics["risk"]["estimate"] = .11
    assert _verdict(row, metrics) == "contradicted"
    assert _verdict(dict(row, comparison="H2"), metrics) == "partial"


def test_exact_twenty_block_boundaries():
    from Unemployment_Forecast_Benchmark.synthetic import _metrics, _verdict
    row = dict(comparison="port1_h6", p_adjusted=.01, effect_size=.1, ci_low=.01)

    def counts(n, issued, correct):
        return dict(eligible=n, issued=issued, correct=correct,
                    coverage=issued/n if n else None, recovery=correct/n if n else None,
                    risk=(issued-correct)/issued if issued else None)

    edge = counts(90, 10, 9)
    assert _verdict(row, _metrics([edge]*20)) == "supported"
    assert _verdict(row, _metrics([edge]*19+[counts(90, 10, 8)])) == "contradicted"
    assert _verdict(row, _metrics([edge]*19+[counts(91, 10, 9)])) == "inconclusive"
    assert _verdict(row, _metrics([counts(100, 10, 10)]*20)) == "supported"
    for missing in (counts(0, 0, 0), counts(90, 0, 0)):
        assert _verdict(row, _metrics([edge]*19+[missing])) == "inconclusive"
