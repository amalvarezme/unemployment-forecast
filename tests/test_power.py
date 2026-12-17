"""The v04 design-power check: simulated power at the planned length, feeding the verdict gate."""

import numpy as np

from Unemployment_Forecast import evaluation
from Unemployment_Forecast_Full import power

QUICK = dict(trials=40, reps=200)


def dev(n=32, sd=0.01, seed=0):
    return np.random.default_rng(seed).normal(0.0, sd, n)


def test_declared_design_constants():
    assert power.TRIALS == 2000 and power.SEED == 43001 and power.TARGET == 0.80
    assert power.PLANNED == {"quarterly": 24, "monthly": 72}
    assert power.ALTERNATIVES == {"retraction_risk": -0.02, "violation": -0.05, "mae_excess": 0.0}


def test_resampling_preserves_the_seasonal_clock():
    seasons = np.arange(32) % 4
    idx = power.clock_blocks(seasons, planned=24, block=4, period=4, rng=np.random.default_rng(1))
    assert len(idx) == 24 and list(seasons[idx]) == [p % 4 for p in range(24)]


def test_a_precise_mae_contrast_passes_and_a_noisy_one_fails():
    specs = {"precise": dict(kind="mean", differences=dev(sd=0.005), alternative=0.0,
                             boundary=evaluation.MARGIN),
             "noisy": dict(kind="mean", differences=dev(sd=0.5, seed=1), alternative=0.0,
                           boundary=evaluation.MARGIN)}
    result = power.family(specs, seasons=np.arange(32) % 4, planned=24, block=4, period=4, **QUICK)
    assert result["precise"]["status"] == "passed" and result["precise"]["power"] >= power.TARGET
    assert result["noisy"]["status"] == "failed" and result["noisy"]["power"] < power.TARGET
    assert result["precise"]["trials"] == 40 and result["precise"]["seed"] == power.SEED


def test_unattainable_rate_shift_is_flagged_not_clipped():
    quota = np.full(32, 10.0)
    old = np.zeros(32)
    old[0] = 1.0     # pooled v3 risk 1/320, below the two-point reduction
    specs = {"H6-risk-GRU": dict(kind="rate", quota=quota, old=old, alternative=-0.02, boundary=0.0)}
    result = power.family(specs, seasons=np.arange(32) % 4, planned=24, block=4, period=4, **QUICK)
    assert result["H6-risk-GRU"]["status"] == "unattainable" and result["H6-risk-GRU"]["power"] is None


def test_too_few_development_dates_withhold_confirmation():
    specs = {"short": dict(kind="mean", differences=dev(n=20), alternative=0.0, boundary=evaluation.MARGIN)}
    result = power.family(specs, seasons=np.arange(20) % 4, planned=24, block=4, period=4, **QUICK)
    assert result["short"]["status"] == "withheld" and result["short"]["power"] is None


def test_a_pilot_subset_never_estimates_power():
    specs = {"precise": dict(kind="mean", differences=dev(sd=0.005), alternative=0.0, boundary=evaluation.MARGIN)}
    result = power.family(specs, seasons=np.arange(32) % 4, planned=24, block=4, period=4, estimate=False,
                          **QUICK)
    assert result["precise"]["status"] == "implementation-check"


def test_power_feeds_the_verdict_gate():
    """A comparison whose simulated power fails reads inconclusive even when its bootstrap would support it."""
    from Unemployment_Forecast_Full import significance
    win = np.random.default_rng(3).normal(-0.5, 0.05, 24)
    specs = {"noisy": dict(kind="mean", differences=dev(sd=0.5, seed=1), alternative=0.0, boundary=evaluation.MARGIN)}
    checked = power.family(specs, seasons=np.arange(32) % 4, planned=24, block=4, period=4, **QUICK)
    rows = significance.primary({"noisy": dict(difference=win, boundary=evaluation.MARGIN, block=4)}, reps=200,
                                hypothesis="J1", experiment="E8", family="J", power=checked)
    assert rows[0]["statistical_verdict"] == "supported" and rows[0]["verdict"] == "inconclusive"


def test_every_h_endpoint_requires_coverage_on_each_resampled_seed_and_reports_padding(tmp_path):
    import json
    # Even with ample pooled quotas, a sparse seed fails the 5% gate on every sampled calendar.
    panel = dict(eligible=np.full(32, 100), quotas=np.array([np.full(32, 10), np.full(32, 1)]))
    specs = {"mae": dict(kind="mean", differences=dev(sd=0.001), alternative=0., boundary=.02,
                         coverage=panel)}
    result = power.family(specs, seasons=np.arange(32) % 4, planned=24, block=4, period=4, family_size=4, **QUICK)
    assert result["mae"]["power"] == 0 and result["mae"]["coverage_failures"] == QUICK["trials"]
    assert result["mae"]["holm_padding"] == 3
    info = json.loads(power.write(tmp_path, result).read_text())["assumptions"]
    assert "in-sample" in info["development"] and "p = 1" in info["multiplicity"]
    # One empty year fails even with enough matched cases and nonempty dates overall.
    quotas = np.full((1, 24), 10)
    quotas[0, 8:12] = 0
    assert not power.covered(dict(eligible=np.full(24, 100), quotas=quotas), np.arange(24))
