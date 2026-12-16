"""Timing probe: one epoch of one fold per arm on this interpreter, written to Results/timing.json.

The scales are copied from protocol v04 and the declared pilot: the pilot scores
every seventh of the 240 linked primary windows; the full run scores all 240 (and
24 monthly windows); each arm fits three seeds of 24 epochs (monthly: 40).
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import numpy as np
import torch as t

from Unemployment_Forecast import accounting, baselines, joint, monthly, releases

from . import experiments

SCALES = {"poc": dict(folds=35, seeds=3, epochs=24), "full": dict(folds=240, seeds=3, epochs=24)}


def arms(source=None, raw=None, context=None):
    """Callables, one per arm; each trains one epoch of one fold."""
    clean, partial, keys, band = experiments.panel(source, dict(stride=7))
    masks = releases.bank(partial)
    jt = joint.data(clean, partial, keys["train"], "fit", band)
    jv = joint.data(clean, partial, keys["val"], "partial", band)
    at, av = experiments.expand(jt), experiments.expand(jv)
    bt = baselines.build(clean, partial, keys["train"], masks, "mixed")
    baselines.anchor(bt, bt["y"])
    bt["base"] = baselines.anchor(bt, beta=bt["beta"])
    bv = baselines.build(clean, partial, keys["val"], masks, "partial", beta=bt["beta"])
    calls = {}
    for encoder in experiments.ENCODERS:
        calls[f"joint-{encoder}"] = lambda e=encoder: joint.fit(jt, jv, e, "joint", 801, 1)
        calls[f"v3-{encoder}"] = lambda e=encoder: baselines.train(bt, bv, e, "ph", 801, 1)
        for arm in accounting.ARMS:
            calls[f"{arm}-{encoder}"] = lambda e=encoder, a=arm: accounting.fit(at, av, e, a, 801, len(joint.IDS), 1)
    z, ctx = monthly.series(raw), monthly.quarterly_context(context)
    train, val, test = monthly.splits(z, ctx)
    for arm in monthly.ARMS:
        calls[f"monthly-{arm}"] = lambda a=arm: monthly.fit(train, val, test, 801, a, 1)
    return calls


def measure(calls, device="cpu"):
    """Seconds per epoch for each arm, after one untimed warm-up call.

    The first call of an arm pays one-off costs (kernel selection, allocator
    growth); the estimator multiplies the measured epoch by every epoch, fold and
    seed, so that cost must not enter the measurement.
    """
    records = []
    for name, call in calls.items():
        call()
        start = time.perf_counter()
        call()
        records.append(dict(host="local", device=device, arm=name, unit="epoch",
                            measuredAt=datetime.now(timezone.utc).isoformat(),
                            secondsPerUnit=time.perf_counter() - start, unitsMeasured=1))
    return records


def record(calls):
    """The timing record in the estimator's schema 1: schema, scales and measurements only."""
    scales = {name: dict(arms=len(calls), **scale) for name, scale in SCALES.items()}
    return dict(schema=1, scales=scales, measurements=measure(calls))


def main(path=None, **sources):
    t.set_num_threads(1)
    probe = record(arms(**sources))
    experiments.publish(path or experiments.PRODUCT / "Results/timing.json", probe)
    return probe


if __name__ == "__main__":
    main()
