"""E1 synthetic anchors and deterministic miniature fits, without panel data."""

import csv

import numpy as np
import pytest
import torch

from Unemployment_Forecast import data, evaluation, forecast


def _csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def _window(root, future=0.):
    dates = [f"{2013+i//4}-Q{i%4+1}" for i in range(21)]
    keys = [dict(scenario="four-Q", variant="price_check", iso="COL", series="test",
                 origin=dates[i], start=dates[i-15], cutoff=dates[i], horizon_periods=h,
                 target=dates[i+h], price_column="cpi", nonoverlap_subset="False")
            for i in (15, 16) for h in (2, 3, 4)]
    _csv(root/"temporal/enrollment/keys.csv", keys)
    rows = [dict(series="test", period=d, unemployment_pct=i+(future if i>16 else 0),
                 gem_fx_lcu_usd=2, cpi=i*.1) for i, d in enumerate(dates)]
    _csv(root/"panel.csv", rows)
    return data.window(root, "four-Q", "COL", dates[16])


def test_expanding_cutoff_masks(tmp_path):
    """Changing future outcomes changes targets but never inputs or scale."""
    sample = _window(tmp_path)
    other = _window(tmp_path, 100.)
    assert sample["targets"] != other["targets"]
    torch.testing.assert_close(sample["z"], other["z"])
    assert sample["periods"] == 17 and sample["scale"] == 4.
    assert sample["constant"] == [False, False, True]
    history, drivers, target = data.examples(sample["z"], sample["leads"])
    assert history.shape == (10, 18)
    assert drivers.shape == (10, 4, 2)
    assert target.isfinite().sum(0).tolist() == [10, 9, 8]
    torch.testing.assert_close(drivers[:, -1], sample["z"][5:15, 1:])
    assert torch.count_nonzero(history[:, 12:]) == 0
    refs = evaluation.references(sample)
    assert refs["seasonal"] == [14., 15., 16.]
    assert refs["persistence"] == [16.]*3


@pytest.mark.parametrize("arm,width", [("ph", 16), ("a", 13), ("b", 57)])
def test_fit_resolves_masked_loss(arm, width, tmp_path):
    """NaNs in training masks do not poison gradients; attribution closes in points."""
    result = forecast.fit(arm, width, _window(tmp_path), seed=0, steps=2)
    assert len(result["history"]) == 2
    assert result["sigma"] > 0 and len(result["means"]) == 3
    for row in result["history"]:
        assert row["loss"] == pytest.approx(row["loss_data"] + row["log_scale"])
    for ref in ("mean", "median"):
        terms = result["attribution"][ref]
        np.testing.assert_allclose(np.add(terms["baseline"], terms["cpi"])+terms["fx"], result["means"])
        assert terms["fx"] == [0.]*3
    if arm == "ph":
        assert len(result["trace"]) == 4
        assert all(abs(r["balance"]) <= 1e-8 for r in result["trace"])
