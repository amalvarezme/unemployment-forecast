"""The linked panel E6, E7 and E8 share at full scale: strata, batches and the recorded fits.

One place builds the batches and runs the fits, so the three experiments see the
same windows, masks, calibrated box and seeds (v04 E6: "using the same fits as
the next experiment"; E7: "Hold timing, anchors, mask assignments, encoders and
random starts matched").

The v3 comparator has three configurations. v04 E7: "Use the same windows and
validation selection rule for the matched v3 comparator ... Both versions
receive identical visible cells and the same pre-2015 calibrated tolerances.
... Log the older v3 fixed-band configuration as sensitivity only. Replay the
archived v3 training mixture separately as a historical check." Read here as:
`primary` trains v3 on the proposed model's paired full and cycling masked
windows with the calibrated box; `fixed-band` keeps those windows with the
archived fixed slack; `archived-mixture` replays the archived mixture (full,
one template, all hidden) with the fixed slack, which is the pilot's
configuration.
"""
from __future__ import annotations

from pathlib import Path

from Unemployment_Forecast import baselines, joint, releases

from Unemployment_Forecast_Full import strata

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v04.md",
    "sections": ["E6", "E7", "E8"],
    "experiments": ["E6", "E7", "E8"],
    "invariants": ["v3_primary_uses_the_calibrated_box"],
}

V3_CONFIGS = {"primary": ("fit", True), "fixed-band": ("fit", False), "archived-mixture": ("mixed", False)}
#: The release mode each stratum is scored under; training cycles masks next to the full release.
MODES = dict(train="fit", val="partial", dev="partial", primary="partial", b2="partial", later="partial",
             natural="natural")


def setup(source=None, scale=None):
    """Load the frozen extract once and derive every stratum's keys (test windows thinned by `stride`)."""
    source = Path(source or releases.SOURCE)
    clean, partial = releases.load(source)
    measured = strata.linked(clean, partial, source)
    parts = releases.windows(clean, partial)
    stride = (scale or {}).get("stride", 1)
    primary = measured["primary"][::stride]
    kept = set(primary)
    keys = dict(train=parts["train"], val=parts["val"], dev=parts["train"] + parts["val"], primary=primary,
                b2=[k for k in measured["b2"] if k in kept], later=measured["later"], natural=measured["natural"])
    ctx = dict(source=source, clean=clean, partial=partial, strata=measured, band=joint.calibrate(clean),
               masks=releases.bank(partial), keys=keys, trained={})
    # v04 E7: "The same observable OLS forecast underlies both, using only the training partition".
    ctx["beta"] = _train(ctx, "primary")["beta"]
    return ctx


def _train(ctx, config):
    """v3's training batch for `config`, its OLS coefficients fitted on the training partition only (cached)."""
    if config not in ctx["trained"]:
        mode, calibrated = V3_CONFIGS[config]
        band = ctx["band"] if calibrated else None
        train = baselines.build(ctx["clean"], ctx["partial"], ctx["keys"]["train"], ctx["masks"], mode, band=band)
        baselines.anchor(train, train["y"])
        train["base"] = baselines.anchor(train, beta=train["beta"])
        ctx["trained"][config] = train
    return ctx["trained"][config]


def v4(ctx, stratum, mode=None):
    """The proposed model's batch for a stratum on the shared OLS anchor, or None when the stratum is empty."""
    keys = ctx["keys"][stratum]
    if not keys:
        return None
    return joint.data(ctx["clean"], ctx["partial"], keys, mode or MODES[stratum], ctx["band"], beta=ctx["beta"])


def v3(ctx, config, strata_=("val", "primary", "later", "natural")):
    """The v3 comparator's training batch (coefficients fitted on it) and scoring batches for `config`."""
    band = ctx["band"] if V3_CONFIGS[config][1] else None
    train = _train(ctx, config)
    out = {"train": train}
    for name in strata_:
        if ctx["keys"][name]:
            out[name] = baselines.build(ctx["clean"], ctx["partial"], ctx["keys"][name], ctx["masks"], MODES[name],
                                        beta=train["beta"], band=band)
            if name in ("primary", "later", "dev"):
                out[name + "_full"] = baselines.build(ctx["clean"], ctx["partial"], ctx["keys"][name], ctx["masks"],
                                                      "full", beta=train["beta"], band=band)
    return out


def fit_v4(run, train, val, encoder, seed, epochs, arm="joint"):
    """The structural model, recorded in the manifest with its per-epoch loss components."""
    def call():
        log = []
        net, chosen = joint.fit(train, val, encoder, arm, seed, epochs, log=log)
        return net, chosen, [dict(model=f"v4-{encoder}", seed=seed, **row) for row in log]
    return run.fit(f"v4-{arm}-{encoder}-{seed}", call, encoder=encoder, arm=f"v4-{arm}", seed=seed,
                   model=lambda r: r[0], selected=lambda r: r[1], log=lambda r: r[2])


def fit_v3(run, batches, encoder, seed, epochs, config="primary"):
    """The re-estimated v3 comparator under one configuration, recorded like any other fit."""
    def call():
        log = []
        net, chosen = baselines.train(batches["train"], batches["val"], encoder, "ph", seed, epochs, log=log)
        return net, chosen, [dict(model=f"v3-{config}-{encoder}", seed=seed, **row) for row in log]
    return run.fit(f"v3-{config}-{encoder}-{seed}", call, encoder=encoder, arm=f"v3-{config}", seed=seed,
                   model=lambda r: r[0], selected=lambda r: r[1], log=lambda r: r[2])


def calendar(ctx):
    """Release calendar rows (country, quarter, state) of every table the extract kept."""
    rows = [(c, q, "complete") for c, q in ctx["clean"]] + [(c, q, "genuine partial") for c, q in ctx["partial"]]
    return sorted(rows)
