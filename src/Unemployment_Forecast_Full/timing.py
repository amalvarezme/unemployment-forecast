"""Timing probe entry for the full run: one epoch of one fit of one arm, on the real inputs.

Run by `skills/remote-parallelism/scripts/timing_probe.py` under this
repository's interpreter, once per arm (`FULL_TIMING_ARM` names it, `--arm`
labels the row):

    FULL_TIMING_ARM=v4-joint-gru .venv/bin/python <skill>/scripts/timing_probe.py --path src \
        --entry Unemployment_Forecast_Full.timing:epoch --arm v4-joint-gru \
        --out Unemployment-Forecast-Full/Results/timing.json --scales "$(... SCALES ...)"

The fits are full-batch: one epoch is one pass over the training windows, and
the test windows add scoring, never epochs. So a stage's training work is
(fits per seed) x seeds x epochs x seconds per epoch, with one chronological
split (`folds` = 1). `SCALES` counts the fits each stage runs per seed
(the pilot's E6-E9: 2 + 4 + 6 + 2; the full run's: 4 + 8 + 10 + 2), with the
protocol's linked seeds and epochs; the national arms' five seeds and forty
epochs are counted at the linked values. Scoring, the exact oracle, the
bootstrap and the design-power simulation are not epochs and are not in this
record.
"""
from __future__ import annotations

import os
from functools import lru_cache

from Unemployment_Forecast import accounting, baselines, joint, monthly
from Unemployment_Forecast_Benchmark import experiments

from Unemployment_Forecast_Full import linked

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v04.md",
    "sections": ["E6", "E7", "E8", "E9"],
    "experiments": ["E6", "E7", "E8", "E9"],
    "invariants": ["timing_epoch_runs_one_epoch_of_the_named_arm"],
}

SCALES = {"poc": dict(arms=14, folds=1, seeds=3, epochs=24), "full": dict(arms=24, folds=1, seeds=3, epochs=24)}
ENV = "FULL_TIMING_ARM"


def arms():
    """Every arm id the full run fits (linked per encoder, then the two national arms)."""
    ids = [f"{kind}-{encoder}" for encoder in experiments.ENCODERS
           for kind in ("v4-joint", "v4-fixed-anchor", "v3-primary", "v3-fixed-band", "v3-archived-mixture",
                        "linked-free", "linked-exact", "linked-fixed_u")]
    return ids + [f"national-{arm}" for arm in monthly.ARMS]


@lru_cache(maxsize=None)
def _linked(source=None):
    ctx = linked.setup(source, experiments.FULL)
    train, val = linked.v4(ctx, "train"), linked.v4(ctx, "val")
    return ctx, train, val, experiments.expand(train), experiments.expand(val)


@lru_cache(maxsize=None)
def _v3(config, source=None):
    return linked.v3(_linked(source)[0], config, ("val",))


@lru_cache(maxsize=None)
def _national():
    z, context = monthly.series(), monthly.quarterly_context()
    return monthly.splits(z, context)


def run_arm(arm, source=None):
    """One epoch of one fit of `arm` at seed 801."""
    if arm not in arms():
        raise ValueError(f"unknown arm {arm!r}; one of {', '.join(arms())}")
    if arm.startswith("national-"):
        train, val, test = _national()
        return monthly.fit(train, val, test, 801, arm.split("-", 1)[1], 1)
    kind, encoder = arm.rsplit("-", 1)
    ctx, train, val, tr, va = _linked(source)
    if kind == "v4-joint":
        return joint.fit(train, val, encoder, "joint", 801, 1)
    if kind == "v4-fixed-anchor":
        return joint.fit(train, val, encoder, "joint", 801, 1, employment=True)
    if kind.startswith("v3-"):
        batches = _v3(kind[3:], source)
        return baselines.train(batches["train"], batches["val"], encoder, "ph", 801, 1)
    return accounting.fit(tr, va, encoder, kind.split("-", 1)[1], 801, len(joint.IDS), 1)


def epoch(settings, wrap):
    """The probe's entry: one epoch of the arm `FULL_TIMING_ARM` names (full batch: one batch)."""
    arm = os.environ.get(ENV)
    if not arm:
        raise ValueError(f"set {ENV} to one of {', '.join(arms())}")
    source = os.environ.get("FULL_TIMING_SOURCE") or None
    for _ in wrap([arm]):
        run_arm(arm, source)


def warm():
    """Build the arm's inputs and run one untimed epoch when the probe imports this module.

    The probe times everything inside `epoch`, and a spawned worker imports this
    module before its clock starts; one-off costs (reading the extract, building
    the batches, the first kernel selection) must not enter seconds per epoch,
    which the estimate multiplies by every epoch and seed.
    """
    arm = os.environ.get(ENV)
    if arm in arms():
        run_arm(arm, os.environ.get("FULL_TIMING_SOURCE") or None)


if os.environ.get("FULL_TIMING_WARM", "1") == "1" and os.environ.get(ENV):
    warm()
