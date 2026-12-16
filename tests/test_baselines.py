"""Baselines see the origin only; the v3 comparator is mask-aware and re-estimable."""

import numpy as np
import pytest
import torch as t

from fixtures import write_source
from Unemployment_Forecast import baselines, releases

t.set_default_dtype(t.float64)
PERIOD = 4


def toy_series(n=44, seed=0, break_at=None):
    """Quarterly (P, E, U) rates with a seasonal pattern, deterministic."""
    rng = np.random.default_rng(seed)
    out = {}
    for i in range(n):
        u = 8 + 1.5 * np.sin(2 * np.pi * i / PERIOD) + 0.1 * i + 0.2 * rng.normal()
        p = 62 + np.cos(2 * np.pi * i / PERIOD) + 0.2 * rng.normal()
        out[i] = (np.array([p, p * (1 - u / 100), u]), i == break_at)
    return out


def perturb(series, first):
    rng = np.random.default_rng(99)
    return {k: ((np.array(v[0]) + 50 * rng.normal(size=3)) if k >= first else v[0], v[1])
            for k, v in series.items()}


def test_baseline_uses_origin_information_only():
    series = toy_series(break_at=12)
    target = 36
    methods = dict(
        seasonal=lambda s: baselines.seasonal_persistence(s, target, PERIOD),
        ols=lambda s: baselines.lagged_ols(s, target, PERIOD),
        sarima=lambda s: baselines.sarima_regression(s, target, PERIOD),
        reference=lambda s: baselines.statsmodels_reference(s, target, PERIOD))
    future = perturb(series, target)            # target and everything after it
    past = perturb(series, target - 10)         # data the baselines legitimately use
    for name, method in methods.items():
        base = np.asarray(method(series))
        np.testing.assert_array_equal(base, method(future))
        assert np.isfinite(base).all()
        if name != "seasonal":
            assert not np.allclose(base, method(past)), name
    assert not np.allclose(baselines.seasonal_persistence(past, target, PERIOD),
                           baselines.seasonal_persistence(series, target, PERIOD))
    # The seasonal lag may not exceed the origin.
    with pytest.raises(KeyError):
        baselines.seasonal_persistence(series, target, 0)
    # A break resets the history; a short post-break segment is refused, not extrapolated.
    short = toy_series(break_at=30)
    with pytest.raises(ValueError, match="uninterrupted"):
        baselines.sarima_regression(short, target, PERIOD)
    with pytest.raises(ValueError, match="uninterrupted"):
        baselines.lagged_ols(short, target, PERIOD)
    segments, starts = baselines.history_segments(short, 35)
    assert starts == [0, 30] and [len(s) for s in segments] == [30, 6]
    assert baselines.history_segments(series, 5)[0][0].shape == (6, 3)
    # A constant series is forecast exactly by the numpy families.
    flat = {i: (np.array([60., 54., 10.]), False) for i in range(40)}
    np.testing.assert_allclose(baselines.sarima_regression(flat, 40, PERIOD), [60, 54, 10], atol=1e-8)
    np.testing.assert_allclose(baselines.lagged_ols(flat, 40, PERIOD), [60, 54, 10], atol=1e-8)
    # The statsmodels cross-check stays close to the conditional grid on the toy series
    # (measured gap 0.24 pp; about 0.01 pp on the Colombian monthly series).
    grid = baselines.sarima_regression(series, target, PERIOD)[2]
    assert abs(baselines.statsmodels_reference(series, target, PERIOD) - grid) < 0.3


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    path = tmp_path_factory.mktemp("baselines") / "cells.csv.gz"
    write_source(path)
    clean, partial = releases.load(path)
    return clean, partial


def test_v3_inputs_and_anchor_use_no_label_and_only_training_coefficients(panel):
    clean, partial = panel
    parts = releases.windows(clean, partial)
    masks = releases.bank(partial)
    train_keys, test_keys = parts["train"][:20], parts["test"][::7][:6]
    train = baselines.build(clean, partial, train_keys, masks, "mixed")
    baselines.anchor(train, train["y"])
    beta = train["beta"]
    before = baselines.build(clean, partial, test_keys, masks, "partial", beta=beta)
    # Overwrite the realised tables of the test targets: only labels may move.
    changed = dict(clean)
    for key in test_keys:
        changed[key] = np.full((3, 3), 1.0)
    after = baselines.build(changed, partial, test_keys, masks, "partial", beta=beta)
    for name in ("x", "design", "base", "lower", "upper", "totals", "active"):
        t.testing.assert_close(before[name], after[name])
    assert not t.allclose(before["y"], after["y"])
    # Coefficients depend on the training partition only: the test labels never enter them.
    again = baselines.build(changed, partial, train_keys, masks, "mixed")
    baselines.anchor(again, again["y"])
    t.testing.assert_close(again["beta"], beta)


@pytest.mark.parametrize("encoder", ["gru", "attention"])
def test_v3_comparator_trains_and_issues_closest_to_zero_shift(panel, encoder):
    clean, partial = panel
    parts = releases.windows(clean, partial)
    masks = releases.bank(partial)
    train = baselines.build(clean, partial, parts["train"][:24], masks, "mixed")
    baselines.anchor(train, train["y"])
    train["base"] = baselines.anchor(train, beta=train["beta"])
    val = baselines.build(clean, partial, parts["val"][:8], masks, "fit", beta=train["beta"])
    net, epoch = baselines.train(train, val, encoder, "v3", 801, epochs=3)
    assert 1 <= epoch <= 3
    out = baselines.shifts(net, val)
    effect = out["effect"]
    # Closest-to-zero admissible endpoint: it lies in the range and is zero if the range straddles zero.
    straddles = (out["lo"] <= 0) & (out["hi"] >= 0)
    assert (effect[straddles] == 0).all()
    assert np.all(np.abs(effect) <= np.maximum(np.abs(out["lo"]), np.abs(out["hi"])) + 1e-12)
    assert out["active"][np.abs(effect) > 0].all()  # an issued correction implies an active release
    forecast = out["forecast"]
    np.testing.assert_allclose(forecast[:, 1], forecast[:, 0] * (1 - forecast[:, 2] / 100), atol=1e-9)
