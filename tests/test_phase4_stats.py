"""Fixed analytical fixtures; no training, test data or random campaign inputs."""
from itertools import product
import json

import pytest

from Unemployment_Forecast_Benchmark.phase4_stats import analyze


def real_rows():
    for i in range(84):
        origin = f"{2014+i//12}-{1+i%12:02}"
        base = dict(origin=origin, lead=6, target=0., scale=2., numerical_ok=True, cost_seconds=1.)
        for arm, mode, path in product(("ph", "a", "b", "ols"), ("level", "seasonal"),
                                       ("hold", "decay3", "mean")):
            value = 1.05 if arm == "ph" else 2.
            if (arm, mode, path) == ("ols", "level", "hold"):
                value = 1.
            if (arm, mode, path) == ("a", "seasonal", "decay3"):
                value = 1.4 - (i % 7) / 10
            yield dict(base, arm=arm, mode=mode, path=path, method="de", mae=value,
                       forecast=value, crps=None if arm == "ols" else 2.)
        for arm in ("arima", "seasonal", "persistence"):
            yield dict(base, arm=arm, mode="reference", path="reference", method="de",
                       mae=3., forecast=3., crps=None)
        for arm, method in product(("ph", "a", "b"), ("hybrid", "single", "mc", "mc6", "hybrid6")):
            value = 1.02 if arm == "ph" else 2.
            yield dict(base, arm=arm, method=method, mode="seasonal", path="decay3",
                       forecast=value, mae=value, crps=1.+i%7/10)


def blocks():
    for b in range(20):
        ports = {f"port{i}": dict(coverage=.5, risk=.02, recovery=.49) for i in range(1, 4)}
        yield dict(block=b, lead=6, numerical_ok=True, stability_ok=True, ph_mae=1.,
                   ols_mae=1.1, persistence_mae=1.2, ph_shap_mae=.2, ols_shap_mae=.3,
                   consensus_risk=.01, magnitude_risk=.01 if b == 3 else .2,
                   consensus_coverage=.8, consensus_recovery=.79, ports=ports,
                   port1_gain=.1, port2_gain=.2, port3_gain=.3,
                   hybrid_mae=1.1, hybrid_risk=.02, de_risk=.12, hybrid_coverage=.6,
                   hybrid_recovery=.588)


def pick(rows, **keys):
    hit, = [r for r in rows if all(r[k] == v for k, v in keys.items())]
    return hit


def test_fixed_families_no_imputed_evidence():
    data = analyze([], [])
    json.dumps(data, allow_nan=False)
    assert len(data["significance"]) == 65 and len(data["significance_e4"]) == 10
    for family in ("significance", "significance_e4"):
        for r in data[family]:
            assert r["p_value"] is r["p_adjusted"] is r["ci_low"] is None
            assert r["verdict"] == "inconclusive" and r["reason"]
    assert all(m["passes"] is None for m in data["margins"])


def test_real_bartlett_dependence_and_full_control_screen():
    rows = list(real_rows())
    data = analyze(rows, [], repetitions=100)
    dm = pick(data["significance"], lead=6, contrast="ph-a")
    assert dm["p_value"] is dm["ci_high"] is None and dm["effect_size"] == pytest.approx(-.05)
    margin = pick(data["margins"], domain="colombia", lead=6, method="de", mode="seasonal", path="decay3")
    assert margin["passes"] and margin["best_control"] == "ols/level/hold/de"
    assert margin["gap"] == pytest.approx(.05) and margin["n"] == 84
    data = analyze(rows[::-1], [], dependence_ok=True, repetitions=100)
    dm = pick(data["significance"], lead=6, contrast="ph-a")
    # h=6, differences (i mod 7)/10 - .35, modified DM and Student(83).
    assert dm["statistic"] == pytest.approx(-3.96476831039369)
    assert dm["p_value"] == pytest.approx(.0001550079868982)
    assert set(dm["sensitivity"]) == {"6", "18"}
    assert pick(data["significance"], lead=6, contrast="ph-b")["p_value"] is None
    assert pick(data["metrics"], domain="colombia", lead=6, arm="ph", mode="seasonal",
                path="decay3", method="de")["mase"] == pytest.approx(.525)
    rows.pop(6)
    assert all(r["passes"] is None for r in analyze(rows, [])["margins"])


def test_zero_margin_and_missing_pairs_are_not_successes():
    rows = list(blocks())
    for row in rows:
        row.update(ols_mae=0., ph_mae=1.e-15)
    margin = pick(analyze([], rows, repetitions=10)["margins"], domain="synthetic", method="de", lead=6)
    assert margin["passes"] is False and margin["gap"] > 0
    with pytest.raises(ValueError, match="duplicate"):
        analyze([], rows + [rows[0]])
    with pytest.raises(ValueError, match="duplicate"):
        analyze(list(real_rows())*2, [])
    assert all(r["p_value"] is None for r in analyze([], rows[:-1])["significance"])


def test_block_signs_and_distinct_holm_families():
    data = analyze(list(real_rows()), list(blocks()), dependence_ok=True)
    json.dumps(data, allow_nan=False)
    c = pick(data["significance"], lead=6, contrast="consensus")
    assert c["ties"] == [3] and c["statistic"] == c["n"] == 19 and c["win_fraction"] == 1.
    assert c["p_value"] == 2**-19
    assert c["p_adjusted"] == 59 * 2**-19
    assert c["effect_size"] == pytest.approx(.19) and c["verdict"] == "supported"
    risk = pick(data["significance_e4"], lead=6, contrast="risk")
    assert risk["p_value"] == 2**-19 and risk["p_adjusted"] == 9 * 2**-19
    assert risk["ci_high"] == pytest.approx(-.1)
    assert pick(data["verdicts"], lead=6)["e4"] == "joint_support"


def test_silence_breaches_and_adverse_effects():
    rows = list(blocks())
    for row in rows:
        row["ports"]["port1"]["risk"] = .10
        row.update(hybrid_risk=.08, de_risk=.02)
    rows[0]["ports"]["port2"].update(risk=None, coverage=0.)
    report = analyze([], rows)
    assert pick(report["significance"], lead=6, contrast="port1")["verdict"] == "failed_screen"
    assert pick(report["significance"], lead=6, contrast="port2")["verdict"] == "inconclusive"
    assert pick(report["significance_e4"], lead=6, contrast="risk")["verdict"] == "adverse"
    rows[12]["hybrid_coverage"] = 0.
    assert pick(analyze([], rows, repetitions=10)["significance_e4"], lead=6,
                contrast="risk")["p_value"] is None


def test_interval_diagnostics_preserve_nonfinite_sets():
    rows = [r for r in real_rows() if r["arm"] == "ph" and r["method"] == "de"
            and r["path"] == "decay3" and r["mode"] == "seasonal"][:4]
    for row, status in zip(rows, ("not_estimable", "empty", "finite", "unbounded")):
        row.update(raw_intervals={"80": [-1., 1.]}, calibrated={"80": dict(
            status=status, covered=status in ("finite", "unbounded"),
            width=1. if status == "finite" else None, score=1. if status == "finite" else None)})
    data = analyze(rows, [])
    cal = pick(data["intervals"], level=80, calibration="calibrated")
    raw = pick(data["intervals"], level=80, calibration="raw")
    assert cal["coverage"] == pytest.approx(2/3) and raw["coverage"] == 1.
    assert cal["n"] == raw["n"] == 3 and cal["finite_n"] == 1
    assert cal["width"] == 1. and raw["width"] == 2.
    assert cal["empty_rate"] == cal["unbounded_rate"] == cal["unsupported_rate"] == .25


def test_frontier_does_not_fill_missing_dimensions():
    rows = list(blocks())
    for r in rows:
        r["methods"] = {
            "de": dict(mae=1., shap_mae=.2, coverage=.6, cost_seconds=2.),
            "hybrid": dict(mae=1.1, shap_mae=.25, coverage=.5, cost_seconds=3.),
            "mc": dict(mae=.99, shap_mae=.22, coverage=.65, cost_seconds=None)}
    results = analyze([], rows, repetitions=10)["pareto"]
    assert pick(results, arm="ph", domain="synthetic", lead=6, method="de")["frontier"] is True
    assert pick(results, arm="ph", domain="synthetic", lead=6, method="hybrid")["frontier"] is False
    assert pick(results, arm="ph", domain="synthetic", lead=6, method="mc")["frontier"] is None


def test_descriptive_contrasts_and_numerical_failures():
    real = list(real_rows())
    for r in real:
        if r["arm"] == "ph" and r["method"] == "hybrid":
            r["numerical_ok"] = False
    sim = list(blocks())
    sim[1]["policies"] = {
        "de": dict(issued=10, correct=8, eligible=100),
        "hybrid": dict(issued=11, correct=11, eligible=110)}
    data = analyze(real, sim, dependence_ok=True, repetitions=100)
    for r in data["significance_e4"]:
        assert r["p_value"] is None and r["reason"]
    effect = pick(data["descriptive"], domain="colombia", lead=6, arm="ph", contrast="interaction")
    assert effect["mae"] == pytest.approx(-.03)
    assert effect["crps"] == pytest.approx(-.7)
    assert "p_value" not in effect


def test_incremental_scoring_cost_cannot_dominate_real_frontier():
    rows=[
        dict(domain="colombia",n=84,lead=6,method=method,mae=loss,cost_seconds=cost)
        for method,loss,cost in [('de',1.,1.),('hybrid',1.2,1.5),('mc6',.8,.001)]]
    from Unemployment_Forecast_Benchmark.phase4_stats import _frontier
    out=list(_frontier(rows))
    assert [r['frontier'] for r in out]==[True,False,None]
    assert out[2]['cost_basis']=='incremental_only'
