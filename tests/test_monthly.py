"""Monthly national benchmark: no interpolation, and histories reset at breaks (J2)."""

import csv
import gzip
import hashlib
import io
import json

import numpy as np
import pytest

from Unemployment_Forecast import accounting, baselines, monthly

BREAKS = [2007 * 12, 2010 * 12, 2022 * 12]


def toy_series(first=2005, last=2025, seed=0, scramble_before=None):
    rng, wild = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    z = {}
    for m in range(first * 12, (last + 1) * 12):
        u = 10 + 1.2 * np.sin(2 * np.pi * m / 12) + 0.15 * np.sin(m / 20) + 0.1 * rng.normal()
        p = 61 + 0.6 * np.cos(2 * np.pi * m / 12) + 0.1 * rng.normal()
        row = np.array([p, p * (1 - u / 100), u])
        if scramble_before is not None and m < scramble_before:
            row = row + 40 * wild.normal(size=3)
        z[m] = (row, m in BREAKS)
    return z


def toy_context():
    """One distinct value per published quarter and channel; the 2018 Q2 CPI is missing."""
    context = {}
    for q in range(2000 * 4, 2026 * 4):
        row = [q - 8000 + .1 * k + 2. for k in range(5)]
        context[q] = row
    context[2018 * 4 + 1] = [None] + context[2018 * 4 + 1][1:]
    return context


def test_no_interpolation_to_monthly():
    context = toy_context()
    # All three months of a quarter see the same eight published quarterly tokens.
    jan, feb, mar = (tokens for tokens in (monthly.tokens(2023 * 12 + k, context) for k in range(3)))
    for other in (feb, mar):
        np.testing.assert_array_equal(jan[0], other[0])
        np.testing.assert_array_equal(jan[1], other[1])
    assert jan[0].shape == (8, 5) == jan[1].shape  # eight quarterly tokens, not twenty-four months
    # Every token value is one raw published quarter, scaled; no value lies between two quarters.
    published = {round(np.clip((v - (25 if name == "advanced_pct" else 0)) / (25 if name == "advanced_pct" else 10), -3, 3), 12)
                 for row in context.values() if all(x is not None for x in row)
                 for name, v in zip(monthly.COLUMNS, row)}
    for value, mask in zip(jan[0].ravel(), jan[1].ravel()):
        assert mask == 0 or round(float(value), 12) in published
    # The next quarter's origin advances by exactly one token and keeps the rest.
    april = monthly.tokens(2023 * 12 + 3, context)
    np.testing.assert_array_equal(april[0][:-1], jan[0][1:])
    assert not np.array_equal(april[0][-1], jan[0][-1])
    # A quarter that was not published is a masked zero, never the mean of its neighbours.
    gap_values, gap_mask = monthly.tokens(2018 * 12 + 11, context)
    assert (gap_mask == 0).any() and (gap_values[gap_mask == 0] == 0).all()
    assert gap_mask[:, 0].min() == 0 and gap_mask[:, 1].min() == 1
    # The design matrix carries the tokens as 8 columns per channel and the masks in one group.
    z = toy_series()
    x, b, raw = monthly.design(z, [2024 * 12 + 3], context)
    tokens = monthly.tokens(2024 * 12 + 2, context)
    np.testing.assert_array_equal(x[0, 6:, :8], tokens[0].T)
    np.testing.assert_array_equal(x[0, 5], tokens[1].ravel())
    assert x[0, 6:, 8:].sum() == 0  # nothing beyond the eight tokens


def test_break_resets_history():
    z = toy_series()
    for b in BREAKS:
        # The break month and the 23 months after it are absent, not zero.
        assert not any(monthly.eligible(z, m) for m in range(b, b + 24))
        assert monthly.eligible(z, b + 24)
        assert monthly.eligible(z, b - 1) is (b - 1 - 24 in z and not any(
            z[k][1] for k in range(b - 24, b)))
    # No history crosses a break: the segment the features read starts at the break.
    segments, starts = baselines.history_segments(z, 2010 * 12 + 40)
    assert starts == [2005 * 12, 2007 * 12, 2010 * 12]
    assert [len(s) for s in segments] == [24, 36, 41]
    # An origin fewer than 24 months after a break is refused by the regression, not extrapolated.
    with pytest.raises(ValueError, match="uninterrupted"):
        baselines.sarima_regression(z, 2010 * 12 + 10, monthly.PERIOD, min_length=monthly.HISTORY)
    # The reset origin's anchor depends on its own segment: scrambling data before the break
    # leaves the eight-month history the model reads untouched.
    start = 2010 * 12 + 24
    scrambled = toy_series(scramble_before=2010 * 12)
    for m in (start, start + 5):
        np.testing.assert_array_equal(baselines.history_segments(z, m - 1)[0][-1][-8:],
                                      baselines.history_segments(scrambled, m - 1)[0][-1][-8:])
    # An empty split is an error, never a silent zero-month panel.
    sparse = {m: v for m, v in z.items() if m < 2008 * 12}
    with pytest.raises(ValueError, match="eligible"):
        monthly.splits(sparse, {})


def test_series_reader_verifies_hashes_and_breaks(tmp_path):
    rows = []
    for m in range(24):
        for code, value in zip(monthly.CODES, (60.0, 54.0, 10.0)):
            rows.append(dict(source="BA:358", time=f"2005M{m % 12 + 1:02d}" if m < 12 else f"2006M{m % 12 + 1:02d}",
                             ref_area="COL", sex="SEX_T", classif1="AGE_YTHADULT_YGE15",
                             indicator=code + "_X", obs_value=str(value),
                             obs_status="B" if (m == 5 and code == "UNE_DEAP") else ""))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    blob = buffer.getvalue().encode()
    (tmp_path / "a.csv.gz").write_bytes(gzip.compress(blob))
    manifest = [dict(file="a.csv.gz", sha256=hashlib.sha256(blob).hexdigest())]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    z = monthly.series(tmp_path)
    assert len(z) == 24 and z[2005 * 12 + 5][1] and not z[2005 * 12 + 4][1]
    np.testing.assert_array_equal(z[2005 * 12][0], [60, 54, 10])
    manifest[0]["sha256"] = "0" * 64
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="hash mismatch"):
        monthly.series(tmp_path)


def test_arms_share_a_start_and_exact_training_closes_the_identity():
    z = toy_series()
    result = monthly.run(z, toy_context(), seeds=(801, 802), epochs=4)
    forecasts, y = result["forecasts"], result["y"]
    assert set(forecasts) == {"free", "exact", "post", "fixed_free", "regression", "protected", "prior_year"}
    assert len(result["months"]) == 24 and y.shape == (24, 3)
    free, exact = np.array(forecasts["free"]), np.array(forecasts["exact"])
    assert free.shape == exact.shape == (2, 24, 3)
    assert accounting.violation_share(exact.reshape(-1, 3)) == 0.0
    assert accounting.violation_share(free.reshape(-1, 3)) > 0.0
    # Post-processing applies to the same stored free forecasts; U survives the immutable projection.
    for seed in range(2):
        np.testing.assert_allclose(forecasts["fixed_free"][seed][:, 2], np.clip(free[seed][:, 2], 0, 100))
        assert accounting.gap(forecasts["post"][seed]).max() <= 1e-8
    # The protected regression keeps the regression's own U and closes only P and E.
    np.testing.assert_allclose(forecasts["protected"][0][:, 2], forecasts["regression"][0][:, 2])
    assert accounting.gap(forecasts["protected"][0]).max() <= 1e-9
    # Prior year is the same month of the previous year, not the previous December.
    np.testing.assert_array_equal(forecasts["prior_year"][0], [z[m - 12][0] for m in result["months"]])
    assert sum(r["selected"] for r in result["logs"] if (r["arm"], r["seed"]) == ("free", 801)) == 1
    rows = monthly.score(forecasts, y)
    assert {r["method"] for r in rows} == set(forecasts) and all(np.isfinite(r["mae_u"]) for r in rows)
    # The mask-only control removes the values and keeps the availability masks.
    control = monthly.mask_only(result["train"])
    assert control["x"][:, 6:].sum() == 0 and (control["x"][:, :6] == result["train"]["x"][:, :6]).all()
    assert result["train"]["x"][:, 6:].any()
    with pytest.raises(ValueError):
        monthly.fit(result["train"], result["val"], result["val"], 801, "soft", 1)


def test_opt_in_monthly_channels_do_not_change_the_fitted_forecasts():
    z, ctx = toy_series(), toy_context()
    default = monthly.run(z, ctx, seeds=(801,), epochs=2)
    split = monthly.run(z, ctx, seeds=(801,), epochs=2, channels=True)
    for name, matrices in default["forecasts"].items():
        np.testing.assert_array_equal(matrices, split["forecasts"][name])
    for plain, row in zip(default["logs"], split["logs"], strict=True):
        assert row.keys() - plain.keys() == {"loss_P", "loss_E", "loss_U", "val_loss_P", "val_loss_E", "val_loss_U"}
        assert all(row[k] == v for k, v in plain.items())
        for total in ("loss", "val_loss"):
            assert np.mean([row[f"{total}_{c}"] for c in "PEU"]) == pytest.approx(row[total])


def test_opt_in_monthly_channels_reject_nonfinite_targets():
    train, val, test = monthly.splits(toy_series(), toy_context())
    train["y"][:] = np.nan
    with pytest.raises(ValueError, match="^Nonfinite objective$"):
        monthly.fit(train, val, test, 801, "free", 2, channels=True)


def test_observing_each_monthly_fit_preserves_logs_predictions_and_model_selection():
    z, ctx = toy_series(), toy_context()
    controls = dict(seeds=(812,), epochs=2, development=True, channels=True)
    default = monthly.run(z, ctx, **controls)
    observed, models = [], []

    def record(arm, seed, call):
        result = call()
        observed.append((arm, seed, result["model"]))
        return result

    instrumented = monthly.run(z, ctx, models=models, run_fit=record, **controls)
    assert observed == models and [(arm, seed) for arm, seed, _ in models] == [("free", 812), ("exact", 812)]
    assert instrumented["logs"] == default["logs"]
    for split in ("forecasts", "development"):
        assert instrumented[split].keys() == default[split].keys()
        for arm, matrices in default[split].items():
            np.testing.assert_array_equal(instrumented[split][arm], matrices)
