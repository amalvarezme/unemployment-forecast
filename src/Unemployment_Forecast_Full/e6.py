"""E6 at full scale: nested disclosure and re-encoding (protocol v04).

The report table v04 declares has three rows -- "Frozen masked context",
"Re-encoded predecessor" and "Re-encoded proposed model" -- with compatible
cases, strict reports, reversals, erasures, non-nested ranges, out-of-box cases,
the largest expansion and the storage error. The predecessor (v3, primary
configuration) is replayed "both with the original masked weights and by
actually recomputing the encoder" on the full release; the proposed model is
audited with `refinement.audit`. Every D stratum (primary, later, natural) is
reported separately, incompatible cases keep reason codes
(`bottleneck.diagnose`), and the deterministic witnesses of the joint proof
(`datasets/ia-hln-v4/JOINT.md`) are checked: the identity case, the
interior-extremum witness and the equal-fit gain examples ("Require the narrow
box to distinguish the gains and the wide box to tie them").
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import torch as t

from Unemployment_Forecast import baselines, bottleneck, cayley, refinement
from Unemployment_Forecast.joint import TOL
from Unemployment_Forecast_Benchmark import experiments

from . import linked, manifest, significance, strata

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v04.md",
    "sections": ["E6"],
    "experiments": ["E6"],
    "invariants": ["jury_witness_narrow_box_separates_gains_and_wide_box_ties", "diagnosis_agrees_with_feasibility"],
}

NAN = float("nan")


def _system(gain):
    """Zero offset, unit first-coordinate state, second-coordinate readout, no forcing or decay."""
    return (t.tensor([[1., 0.]]), t.tensor([[0., 0.]]), t.tensor([[0., 1.]]), t.tensor([[0., 0.]]),
            t.tensor([0.]), t.tensor([float(gain)]))


def _worst_squared(box, gain):
    lo, hi, ok = bottleneck.interval(*box)
    assert ok[0]
    low, high = cayley.envelope(t.tensor(lo), t.tensor(hi), *_system(gain))
    return float(max(low.square().item(), high.square().item()))


def witnesses():
    """JOINT.md's deterministic witnesses, each a check that can fail."""
    args = _system(2)
    ends = [float(cayley.response(t.tensor([k]), *args)) for k in (0.5, 2.0)]
    low, high = cayley.envelope(t.tensor([0.5]), t.tensor([2.0]), *args)
    direct = refinement.direct_range(t.tensor([0.5]), t.tensor([2.0]), args)
    wide = (np.where(np.eye(3, dtype=bool), 100., NAN)[None], np.full((1, 3), 300.), np.full((1, 3), 300.),
            np.array([[900., 900.]]))
    narrow_visible = np.full((3, 3), 100.)
    narrow_visible[[0, 1, 2], [1, 2, 0]] = NAN
    narrow = (narrow_visible[None], np.full((1, 3), 295.), np.full((1, 3), 305.), np.array([[885., 915.]]))
    worst = {name: [_worst_squared(box, g) for g in (1, 2)] for name, box in (("wide", wide), ("narrow", narrow))}
    identity = max(abs(float(cayley.response(t.tensor([0.]), *_system(g)))) for g in (1, 2))
    return dict(interior_endpoint_only=ends, interior_range=[float(low), float(high)],
                interior_direct=[float(direct[0]), float(direct[1])],
                interior_extremum=bool(abs(float(high) - 1) <= TOL and abs(float(direct[1]) - float(high)) <= 1e-6
                                       and max(ends) < float(high) - 1e-6),
                identity_zero=identity <= TOL, worst_squared=worst,
                wide_tie=abs(worst["wide"][0] - worst["wide"][1]) <= TOL,
                narrow_separates=worst["narrow"][1] > worst["narrow"][0] + TOL)


def _reasons(visible, lower, upper, totals, invalid):
    if not invalid.any():
        return {}
    codes = bottleneck.diagnose(*(np.asarray(x)[invalid] for x in (visible, lower, upper, totals)))
    return dict(Counter({name: int(flags.sum()) for name, flags in codes.items() if flags.any()}))


def _events(correction, effect):
    issued = np.abs(correction) > TOL
    known = np.isfinite(effect)
    return dict(strict=int(issued.sum()), reversals=int((issued & known & (np.abs(effect) > TOL)
                                                          & (correction * effect < 0)).sum()),
                erasures=int((issued & known & (np.abs(effect) <= TOL)).sum()),
                unknown=int((issued & ~known).sum()))


def predecessor(net, masked, full, m):
    """v3 audited twice: frozen masked weights on the realised table, and the encoder recomputed on it."""
    sh = baselines.shifts(net, masked)
    correction = np.where(sh["active"], sh["effect"], 0.)
    reasons = _reasons(masked["visible"].numpy(), masked["lower"].numpy(), masked["upper"].numpy(),
                       masked["totals"].numpy(), ~masked["feasible"].numpy())
    base = dict(compatible=int(masked["feasible"].sum()), out_of_box=None, storage_error=None, reasons=reasons)
    frozen = dict(base, method="Frozen masked context", **_events(correction, sh["frozen_shift"]),
                  non_nested=None, largest_expansion=None)
    if full is None:
        return [frozen]
    fs = baselines.shifts(net, full)
    key = np.arange(len(correction)) // m
    effect = np.where(fs["active"], fs["effect"], 0.)[key]
    both = sh["active"] & fs["active"][key]
    expansion = np.maximum(0, np.maximum(sh["lo"] - fs["lo"][key], fs["hi"][key] - sh["hi"]))
    again = dict(base, method="Re-encoded predecessor", **_events(correction, effect),
                 non_nested=int((both & ((fs["lo"][key] < sh["lo"] - TOL) | (fs["hi"][key] > sh["hi"] + TOL))).sum()),
                 largest_expansion=float(expansion[both].max()) if both.any() else 0.0)
    return [frozen, again]


def run(out, scale=None, source=None):
    out = Path(out)
    scale = {**experiments.FULL, **(scale or {})}
    record = manifest.Run("E6", out, scale)
    ctx = linked.setup(source, scale)
    record.inputs(releases=ctx["source"])
    train, val = linked.v4(ctx, "train"), linked.v4(ctx, "val")
    scored = {s: linked.v4(ctx, s) for s in ("primary", "later", "natural")}
    v3 = linked.v3(ctx, "primary")
    m = len(ctx["masks"])
    check = experiments.direct_check()
    state, drive, _, decay, offset, gain = check["system"]
    storage = max(float(refinement.storage_residual(k, state, drive, decay, offset, gain).max())
                  for k in (check["lo"], check["hi"], (check["lo"] + check["hi"]) / 2))
    rows, logs = [], []
    for encoder in experiments.ENCODERS:
        for seed in scale["seeds"]:
            fitted = linked.fit_v4(record, train, val, encoder, seed, scale["epochs"])
            old = linked.fit_v3(record, v3, encoder, seed, scale["epochs"])
            for result in (fitted, old):
                if result is not None:
                    logs += result[2]
            for stratum, d in scored.items():
                if d is None:
                    continue
                common = dict(encoder=encoder, seed=seed, stratum=stratum)
                if fitted is not None:
                    audit = refinement.audit(fitted[0], d)
                    reasons = _reasons(d["shown"], *d["box"], ~d["valid"].numpy())
                    rows.append(dict(common, method="Re-encoded proposed model", storage_error=storage,
                                     reasons=reasons, unknown=None, **audit))
                if old is not None and stratum in v3:
                    rows += [dict(common, **r) for r in predecessor(old[0], v3[stratum], v3.get(stratum + "_full"),
                                                                    m if stratum != "natural" else 1)]
    report = []
    for method in ("Frozen masked context", "Re-encoded predecessor", "Re-encoded proposed model"):
        for stratum in scored:
            mine = [r for r in rows if r["method"] == method and r["stratum"] == stratum]
            if not mine:
                continue
            total = {k: sum(r[k] for r in mine if r.get(k) is not None)
                     for k in ("compatible", "strict", "reversals", "erasures", "non_nested", "out_of_box")}
            expansions = [r["largest_expansion"] for r in mine if r.get("largest_expansion") is not None]
            report.append(dict(method=method, stratum=stratum, fits=len(mine), **total,
                               largest_expansion=max(expansions) if expansions else None,
                               storage_error=storage if method == "Re-encoded proposed model" else None))
    w = witnesses()
    proposed = [r for r in rows if r["method"] == "Re-encoded proposed model" and r["stratum"] == "primary"]
    summary = dict(experiment="E6", scale=scale["label"], fits=sum(r["status"] == "ok" for r in record.record["runs"]),
                   failed_fits=sum(r["status"] == "failed" for r in record.record["runs"]),
                   proposed_non_nested=sum(r["non_nested"] for r in proposed),
                   proposed_strict=sum(r["strict"] for r in proposed),
                   proposed_reversals=sum(r["reversals"] for r in proposed),
                   proposed_erasures=sum(r["erasures"] for r in proposed),
                   closed_form_vs_direct_pp=check["gap"], storage_error=storage,
                   witnesses_gate=bool(w["wide_tie"] and w["narrow_separates"] and w["interior_extremum"]
                                       and w["identity_zero"]))
    summary["gate"] = bool(summary["proposed_non_nested"] == 0 and summary["proposed_strict"] > 0
                           and check["gap"] <= 1e-6 and storage <= TOL and summary["witnesses_gate"])
    experiments.publish(out / "tables/audit.json", rows)
    experiments.publish(out / "tables/report.json", report)
    experiments.publish(out / "tables/witnesses.json", w)
    significance.history(out, "e6", logs)
    experiments.publish(out / "tables/loss-trajectory.json", significance.loss_trajectory(
        logs, ("loss_point", "loss_endpoint", "loss_embedding", "loss")))
    strata.record(out, {k: v for k, v in ctx["strata"].items() if k != "b2"})
    record.splits({k: ctx["keys"][k] for k in ("train", "val", "primary", "later", "natural")})
    record.calendar(linked.calendar(ctx))
    record.masks(ctx["masks"])
    record.controls(["v3 frozen masked weights", "v3 re-encoded on the full release", "direct midpoint solve",
                     "endpoint-only evaluator (magnitude only)"])
    record.abstention("a strict correction that becomes zero is an erasure, never a successful abstention")
    record.write()
    experiments.publish(out / "summary.json", summary)
    return summary
