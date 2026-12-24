"""The readings of the adopted PSANH: gate, resolved errors only, and the interval pilot's own numbers."""
import numpy as np
import pytest

from Unemployment_Forecast import adopted as M
from Unemployment_Forecast import readings as R


def test_no_reading_before_the_protocol(monkeypatch, tmp_path):
    monkeypatch.setattr(M, "PROTOCOL_FILE", tmp_path / "missing-v21.md")
    for call in (M.report, lambda: M.levels(2023), lambda: M.early(2008)):
        with pytest.raises(SystemExit, match="V21_GATE"):
            call()


def test_quantile_is_the_split_conformal_rank():
    assert M.quantile(range(1, 20)) == 18 and M.quantile(range(1, 10)) == 9 and M.quantile(range(1, 9)) == float("inf")


def test_widths_ignore_errors_not_resolved_at_the_origin():
    rng = np.random.default_rng(0)
    paths = {(c, o): (np.zeros(4), rng.normal(size=4)) for c in "abcdef" for o in range(30)}
    group = dict.fromkeys("abcdef", "G")
    before = M.widths(paths, [20], group)
    later = {k: (f, np.where(k[1] + np.arange(1, 5) > 20, 99., y)) for k, (f, y) in paths.items()}
    after = M.widths(later, [20], group)
    for a, b in zip(before, after):
        assert np.array_equal(a["G", 20], b["G", 20])


@pytest.mark.parametrize("version,coverage,band", [(M.PSANH, .929, .936), (M.AR, .933, .912)])
def test_the_interval_pilot_is_reproduced(version, coverage, band):
    """datasets/uncertainty-pilot, method A, targets of 2015 to 2019."""
    group, paths = dict(R.groups()), M.pilot_paths(version)
    low, high = 2015 * 4, 2019 * 4 + 3
    keys = [k for k in paths if k[1] >= low - 4 and k[1] + 1 <= high]
    cell, wide = M.widths(paths, [k[1] for k in keys], group)
    hits, joint = [], []
    for k in keys:
        f, y = paths[k]
        miss, target = np.abs(f - y), k[1] + np.arange(1, 5)
        use = np.isfinite(miss) & (target >= low) & (target <= high)
        hits += list((miss <= cell[group[k[0]], k[1]])[use])
        if use.all():
            joint.append((miss <= wide[group[k[0]], k[1]]).all())
    assert round(float(np.mean(hits)), 3) == coverage and round(float(np.mean(joint)), 3) == band
