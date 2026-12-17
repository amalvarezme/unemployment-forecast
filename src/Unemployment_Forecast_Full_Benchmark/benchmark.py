"""Reduce the five full-run records into one summary with the pilot's own reduction, never a prospective claim."""
from __future__ import annotations

from Unemployment_Forecast_Benchmark.benchmark import EXPERIMENTS, MODULES, reduce as _reduce

from Unemployment_Forecast_Full.timing import epoch as probe

__all__ = ["EXPERIMENTS", "MODULES", "CLAIM", "probe", "reduce", "run"]

CLAIM = "descriptive: retrospective development lane D at the protocol scale; no prospective verdict"


def reduce(records):
    """The pilot's reduction (`Unemployment_Forecast_Benchmark.benchmark.reduce`) under the full run's claim."""
    return _reduce(records, claim=CLAIM)


def run(names=EXPERIMENTS, scale=None):
    """Compute the named experiments in order at the protocol scale and return the reduced summary."""
    from Unemployment_Forecast_Full import steps

    unknown = [n for n in names if n not in EXPERIMENTS]
    if unknown:
        raise ValueError(f"unknown experiment {unknown}")
    for name in names:
        steps.compute(name, scale)
    return steps.summary()
