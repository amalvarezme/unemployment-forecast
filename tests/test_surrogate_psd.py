"""E13 (protocol v13): surrogate check of the port-Hamiltonian reading."""
import numpy as np

from Unemployment_Forecast import surrogate_psd as sp


def test_shares_count_psd_and_at_least_observed():
    mins = np.array([-0.2, -0.01, 0.0, 0.03, 0.05])
    psd, at_least = sp.shares(mins, observed=0.03)
    assert psd == 0.6            # 0.0, 0.03 and 0.05 are positive semidefinite
    assert at_least == 0.4       # 0.03 and 0.05 reach the observed smallest eigenvalue


def test_reading_follows_the_declared_rule():
    assert sp.reading(0.049) == "distinguished from smoothing"
    assert sp.reading(0.05) == "not distinguished from smoothing"
    assert sp.reading(0.9) == "not distinguished from smoothing"


def test_reproduction_check_matches_recorded_surrogate_row():
    row = "| Goodwin (employment rate, wage share) | +0.068 | [-0.026, +0.009] | 0.000 | +0.023 | [+0.039, +0.042] |"
    assert sp.reproduces(row, w_range=(-0.0262, 0.0089), d_range=(0.0391, 0.0418))
    assert not sp.reproduces(row, w_range=(-0.0262, 0.0089), d_range=(0.0391, 0.0450))


def test_smallest_eigenvalue_of_the_symmetric_part():
    A = np.array([[-0.1, 0.3], [-0.5, -0.2]])
    assert np.isclose(sp.rmin(A), np.linalg.eigvalsh(-(A + A.T) / 2)[0])
