"""Timing probe entry for the full run: one epoch of one fit of one arm, on the real inputs.

Run by `skills/remote-parallelism/scripts/timing_probe.py` under this
repository's interpreter, once per arm (`FULL_TIMING_ARM` names it, `--arm`
labels the row):

    FULL_TIMING_ARM=v4-joint-gru .venv/bin/python <skill>/scripts/timing_probe.py --path src \
        --entry Unemployment_Forecast_Full.timing:epoch --arm v4-joint-gru \
        --out Unemployment-Forecast-Full/Results/timing.json --scales "$(... SCALES ...)"

Use a new record for a new design: the probe reads scales from existing
records rather than updating them. EPOCH_COUNTS gives the actual weight of
each distinct fit type, including repeated fits in different experiments:
pilot (2 + 4 + 6) × 3 × 24 linked plus 2 × 3 × 40 national = 1,104 epochs;
full (4 + 18 + 10) × 3 × 24 linked plus 2 × 5 × 40 national = 2,704 epochs.

The shared CLI multiplies one unweighted mean epoch time by a homogeneous
scale. Its integer SCALES round work up to 16 and 38 linked-arm equivalents
(72 epochs each), NOT counts of distinct probes or a bound on wall time.
Only the workload is rounded up: differing arm speeds can bias time either
way. For a weighted training estimate multiply each arm's own measured
seconds per epoch by its EPOCH_COUNTS entry and sum. Do not infer full-job
time: scoring, the exact oracle, bootstrap and power simulation are not
covered by an epoch probe.
"""
from __future__ import annotations

import os
from collections import Counter
from functools import lru_cache
from math import ceil

from Unemployment_Forecast import accounting, baselines, joint, monthly
from Unemployment_Forecast_Benchmark import experiments

from Unemployment_Forecast_Full import e7, e8, linked

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v04.md",
    "sections": ["E6", "E7", "E8", "E9"],
    "experiments": ["E6", "E7", "E8", "E9"],
    "invariants": ["timing_epoch_runs_one_epoch_of_the_named_arm"],
}

ENV = "FULL_TIMING_ARM"
ACCOUNTING = tuple(f"linked-{arm}" for arm in accounting.ARMS)
PILOT_FITS = ("v4-joint", "v4-joint", "v3-archived-mixture", *ACCOUNTING)
FULL_FITS = (
    "v4-joint", "v3-primary",  # E6
    "v4-joint", *(f"v3-{config}" for config in linked.V3_CONFIGS), *(f"v4-{arm}" for arm in e7.ABLATIONS),  # E7
    *ACCOUNTING, "v4-joint", "v4-fixed-anchor",  # E8
)


def _epoch_counts(scale, fits):
    linked_epochs = len(scale["seeds"]) * scale["epochs"]
    national_epochs = len(scale.get("national_seeds", scale["seeds"])) * monthly.SETTINGS["epochs"]
    counts = Counter(fits)
    return {f"{kind}-{enc}": count * linked_epochs for enc in experiments.ENCODERS for kind, count in counts.items()} | {
        f"national-{arm}": national_epochs for arm in monthly.ARMS}


STAGES = {"poc": experiments.POC, "full": experiments.FULL}
EPOCH_COUNTS = {"poc": _epoch_counts(experiments.POC, PILOT_FITS), "full": _epoch_counts(experiments.FULL, FULL_FITS)}
SCALES = {stage: dict(arms=ceil(sum(EPOCH_COUNTS[stage].values()) / (len(scale["seeds"]) * scale["epochs"])),
                      folds=1, seeds=len(scale["seeds"]), epochs=scale["epochs"])
          for stage, scale in STAGES.items()}


def arms():
    """Every arm id the full run fits (linked per encoder, then the two national arms)."""
    return list(EPOCH_COUNTS["full"])


@lru_cache(maxsize=None)
def _linked(source=None):
    ctx = linked.setup(source, experiments.FULL)
    train, val = e8.batch(ctx, "train"), e8.batch(ctx, "val")
    return ctx, train, val, train["matched"], val["matched"]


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
        return monthly.fit(train, val, {k: test[k] for k in ("x", "b")}, 801, arm.split("-", 1)[1], 1, channels=True)
    kind, encoder = arm.rsplit("-", 1)
    ctx, train, val, tr, va = _linked(source)
    if kind == "v4-fixed-anchor":
        return joint.fit(dict(train, base=tr["base"]), dict(val, base=va["base"]), encoder, "joint", 801, 1,
                         log=[], employment=True)
    if kind.startswith("v4-"):
        return joint.fit(train, val, encoder, kind[3:], 801, 1, log=[])
    if kind.startswith("v3-"):
        batches = _v3(kind[3:], source)
        fit = baselines.train if kind == "v3-archived-mixture" else baselines.train_matched
        return fit(batches["train"], batches["val"], encoder, "ph", 801, 1, log=[])
    return accounting.fit(tr, va, encoder, kind.split("-", 1)[1], 801, len(joint.IDS), 1, channels=True)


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
