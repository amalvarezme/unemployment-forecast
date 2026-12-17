"""Local steps of the full run: one notebook per experiment, executed with this interpreter.

`compute(name)` is what a notebook calls to produce an experiment's records at
the protocol scale in the full product's own results folder (`output(name)`);
`e5`..`e9` are the Smith steps that execute those notebooks in place.
"""
from __future__ import annotations

import json
from pathlib import Path

from Unemployment_Forecast_Benchmark import benchmark, experiments, runner
from Unemployment_Forecast_Full import e5 as _e5, e6 as _e6, e7 as _e7, e8 as _e8, e9 as _e9
from Unemployment_Forecast_Full_Benchmark import benchmark as full_benchmark

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v04.md",
    "sections": ["E5", "E6", "E7", "E8", "E9"],
    "experiments": ["E5", "E6", "E7", "E8", "E9"],
    "invariants": ["full_product_is_separate_from_the_pilot"],
}

REPO = Path(__file__).resolve().parents[2]
PRODUCT = REPO / "Unemployment-Forecast-Full"
RESULTS = PRODUCT / "Results"
SCALE = experiments.FULL
MODULES = {"e5": _e5, "e6": _e6, "e7": _e7, "e8": _e8, "e9": _e9}


def output(name):
    if name not in benchmark.EXPERIMENTS:
        raise ValueError(f"unknown experiment {name!r}")
    return RESULTS / name


def compute(name, scale=None, **sources):
    """Run one experiment at the protocol scale (or `scale`) and return its summary."""
    output(name)
    return MODULES[name].run(output(name), {**SCALE, **(scale or {})}, **sources)


def summary():
    records = {n: json.loads((output(n) / "summary.json").read_text())
               for n in benchmark.EXPERIMENTS if (output(n) / "summary.json").is_file()}
    return full_benchmark.reduce(records)


def e5():
    runner.rehearse("e5", PRODUCT)


def e6():
    runner.rehearse("e6", PRODUCT)


def e7():
    runner.rehearse("e7", PRODUCT)


def e8():
    runner.rehearse("e8", PRODUCT)


def e9():
    runner.rehearse("e9", PRODUCT)
