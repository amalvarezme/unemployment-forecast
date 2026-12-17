"""Render the full-run records with the pilot's renderers; only the objective differs."""
from __future__ import annotations

from Unemployment_Forecast_Benchmark.verdict import conclusion, conclusions, render
from Unemployment_Forecast_Full.figures import draw

__all__ = ["objective", "render", "conclusions", "conclusion", "draw"]


def objective():
    return ("Run E5 to E9 at the full protocol v04 scale on the retrospective development data (lane D): every "
            "published mask against the exact oracle, every stratum, the v3 sensitivities and the statistical "
            "controls, with families H and J tested under Holm and every v04 gate (coverage, design power, "
            "missing comparisons). Aim for an endpoint discrepancy of at most 1e-9 pp, zero non-nested ranges, "
            "fewer accounting violations than the free network and an upper bound below the 0.020 pp margin; "
            "lower is better for every error and violation. Development data cannot give a prospective verdict.")
