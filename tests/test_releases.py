"""Invariants of the quarterly release adapter (proposal r13, Model and Data and evaluation)."""

import numpy as np
import pytest
import torch

from fixtures import FIRST, TEMPLATE_CELLS, write_source
from Unemployment_Forecast import releases


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    path = tmp_path_factory.mktemp("releases") / "cells.csv.gz"
    full, gaps = write_source(path)
    clean, partial = releases.load(path)
    return full, gaps, clean, partial, path


def test_history_ends_before_masked_release(panel):
    full, _, clean, partial, _ = panel
    keys = [("AUT", 2016 * 4 + 1), ("BEL", 2018 * 4)]
    history, disclosed, rates = releases.examples(clean, partial, keys)
    for i, (country, q) in enumerate(keys):
        # The history is exactly the tables at q-4, q-3, q-2: neither q-1 nor q.
        np.testing.assert_array_equal(history[i], [clean[country, q - lag] for lag in (4, 3, 2)])
        np.testing.assert_array_equal(disclosed[i], clean[country, q - 1])
    # Changing the disclosed table or the target must not move the history.
    changed = dict(clean)
    for country, q in keys:
        changed[country, q - 1] = np.full((3, 3), 7.)
        changed[country, q] = np.full((3, 3), 9.)
    other_history, other_disclosed, other_rates = releases.examples(changed, partial, keys)
    np.testing.assert_array_equal(other_history, history)
    assert not np.array_equal(other_disclosed, disclosed)
    assert not torch.equal(other_rates, rates)
    # A genuinely partial q-1 release is the object of disclosure, not a history lag.
    natural = ("AUT", 2024 * 4 + 2)
    assert natural in releases.windows(clean, partial)["natural"]
    nat_history, nat_disclosed, _ = releases.examples(clean, partial, [natural])
    assert np.isnan(nat_disclosed).any() and np.isfinite(nat_history).all()
    # A window whose q-2 table is missing is not eligible at all.
    trimmed = {k: v for k, v in clean.items() if k != ("AUT", 2016 * 4 + 1 - 2)}
    assert ("AUT", 2016 * 4 + 1) not in releases.windows(trimmed, partial)["train"] + \
        releases.windows(trimmed, partial)["test"]
    assert ("AUT", 2016 * 4 + 1) in releases.windows(clean, partial)["train"]
    # Future availability never reselects an earlier window (frozen peer cohort).
    without_last = {k: v for k, v in clean.items() if k != ("AUT", 2025 * 4 + 2)}
    assert releases.windows(without_last, partial)["train"] == releases.windows(clean, partial)["train"]


def test_absent_not_zero(panel):
    full, gaps, clean, partial, _ = panel
    assert set(partial).isdisjoint(clean)
    genuine = partial["AUT", 2024 * 4 + 1]
    assert np.isnan(genuine[0, 1]) and genuine[0, 1] != 0.0
    assert np.isfinite(genuine).sum() == 8
    # An observed zero is kept as a number; an unpublished cell is NaN, never 0.
    bank = releases.bank(partial)
    assert bank.shape == (len(TEMPLATE_CELLS), 3, 3)
    assert bank.sum(axis=(1, 2)).tolist() == [len(cells) for cells in TEMPLATE_CELLS]
    shown = releases.mask_release(clean["AUT", 2016 * 4], bank[0])
    assert np.isnan(shown).sum() == 1
    assert (shown[np.isfinite(shown)] > 0).all()
    zeroed = np.array(clean["AUT", 2016 * 4])
    zeroed[0, 1] = 0.0
    assert np.isfinite(releases.mask_release(zeroed, np.zeros((3, 3), bool))[0, 1])
    # The masked cell's true value is discarded by the mask.
    altered = np.array(clean["AUT", 2016 * 4])
    altered[0, 1] = 12345.
    np.testing.assert_array_equal(releases.mask_release(altered, bank[0]),
                                  releases.mask_release(clean["AUT", 2016 * 4], bank[0]))


def test_window_selection_and_hide_modes(panel):
    _, _, clean, partial, _ = panel
    parts = releases.windows(clean, partial)
    assert ("ZZZ", 2016 * 4) not in parts["train"]  # not a frozen peer
    assert ("AUT", 2024 * 4 + 2) in parts["natural"]
    assert ("AUT", 2024 * 4 + 2) not in parts["test"]
    templates = releases.bank(partial)
    assert releases.hide_pattern(templates, 5, "partial").shape == (5, len(templates), 3, 3)
    fit = releases.hide_pattern(templates, 5, "fit")
    assert fit.shape == (5, 2, 3, 3) and not fit[:, 0].any() and fit[:, 1].any(axis=(1, 2)).all()
    assert releases.hide_pattern(templates, 2, "none").all()
    assert not releases.hide_pattern(templates, 2, "full").any()
    with pytest.raises(ValueError):
        releases.hide_pattern(templates, 2, "other")


def test_loader_rejects_invalid_cells(tmp_path):
    path = tmp_path / "cells.csv.gz"
    write_source(path, gaps={})
    import gzip
    text = gzip.open(path, "rt").read().replace("Eurostat,Q,NSA,thousands,15-74,2013-Q1,AUT,E,E,",
                                                 "Eurostat,Q,NSA,thousands,15-74,2013-Q1,AUT,E,E,-")
    with gzip.open(path, "wt") as out:
        out.write(text)
    with pytest.raises(ValueError, match="Invalid source cell"):
        releases.load(path)
