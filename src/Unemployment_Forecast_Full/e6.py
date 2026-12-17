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

from Unemployment_Forecast import baselines, bottleneck, cayley, joint, refinement
from Unemployment_Forecast.joint import TOL
from Unemployment_Forecast_Benchmark import experiments

from Unemployment_Forecast_Full import linked, manifest, significance, strata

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


def disclosure(net, d, i, label, grid=41):
    """Raw material of the nested diagram for row `i`: cycle and response envelopes before and after
    each disclosure, the skew and dissipation terms, the zero-cycle comparison and the full re-encoding."""
    with t.no_grad():
        args = tuple(v[d["index"]][i:i + 1] for v in net.context(d))
        state, drive, read, decay, offset, gain = args
        lo, hi = (x[i] for x in net(d))
        refined = refinement.refine_batch(d)
        rows = [j for j, old in enumerate(refined["old"].tolist()) if old == i]
        r_lo, r_hi = net(refined) if rows else (t.zeros(0), t.zeros(0))
        truth = d["truth"][i]
        known = bool(t.isfinite(truth))
        span = [float(d["lo"][i]), float(d["hi"][i]), 0.0] + ([float(truth)] if known else [])
        k = t.linspace(min(span), max(span), grid, dtype=t.float64)
        curve = cayley.response(k, *(a.expand(grid, *a.shape[1:]) for a in args))
        ends = t.stack([d["lo"][i], d["hi"][i]])
        residual = refinement.storage_residual(ends, *(a.expand(2, *a.shape[1:]) for a in
                                                       (state, drive, decay, offset, gain)))
        complete = float(net(d, d["truth"])[i]) if known else None
        correction = float(joint.decision({k_: v[i:i + 1] for k_, v in d.items()
                                               if k_ in ("lo", "hi", "valid")}, lo[None], hi[None])[0])
    return dict(label=label, country=d["keys"][i][0], quarter=strata.quarter_label(d["keys"][i][1]),
                masked=dict(cycle=[float(d["lo"][i]), float(d["hi"][i])], response=[float(lo), float(hi)],
                            correction=correction),
                disclosures=[dict(cycle=[float(refined["lo"][j]), float(refined["hi"][j])],
                                  response=[float(r_lo[j]), float(r_hi[j])]) for j in rows],
                full=dict(cycle=float(truth) if known else None,
                          response=complete),
                zero_cycle=dict(response=0.0, anchor_U=float(d["base"][i, 2]), correction=correction),
                terms=dict(skew_gain=float(gain[0]), dissipation=decay[0].tolist(), offset=float(offset[0]),
                           state=state[0].tolist(), drive=drive[0].tolist(), readout=read[0].tolist(),
                           storage_residual_at_endpoints=residual.tolist()),
                curve=dict(k=k.tolist(), response=curve.tolist()))


def illustrate(net, d, encoder, seed):
    """The first eligible country-date and the first out-of-box case, if any, for one fit."""
    with t.no_grad():
        delta = joint.decision(d, *net(d))
    order = sorted(range(len(d["keys"])), key=lambda i: (d["keys"][i][1], d["keys"][i][0], i))
    known, inside = (d[k].numpy() for k in ("known", "inside"))
    first = linked.first_pair(d)
    out_of_box = next((i for i in order if abs(float(delta[i])) > TOL and known[i] and not inside[i]), None)
    rows = [disclosure(net, d, i, label) for i, label in ((first, "first eligible"), (out_of_box, "first out-of-box"))
            if i is not None]
    return dict(encoder=encoder, seed=seed, cases=rows, out_of_box_found=out_of_box is not None)


def interior_curve(points=61):
    """The interior-extremum fixture's response over [0.5, 2] (JOINT.md), for the same diagram."""
    k = t.linspace(.5, 2., points, dtype=t.float64)
    args = _system(2)
    return dict(k=k.tolist(), response=cayley.response(k, *(a.expand(points, *a.shape[1:]) for a in args)).tolist())


SEQUENCES = ("row-major", "reverse", "full")


def _retention(delta, cycle_lo, next_delta, next_lo, next_hi):
    """Compare both signs of a strict joint declaration on feasible transitions only."""
    events = _events(delta, next_delta)
    issued = np.abs(delta) > TOL
    # A strict correction implies that the previous cycle interval excluded zero.
    cycle_lost = np.where(cycle_lo > TOL, next_lo <= TOL, next_hi >= -TOL)
    lost = issued & (cycle_lost | (np.sign(delta) != np.sign(next_delta)))
    return dict(strict_checked=events["strict"], reversals=events["reversals"], erasures=events["erasures"],
                cycle_lost_signs=int((issued & cycle_lost).sum()), lost_signs=int(lost.sum()))


@t.no_grad()
def _proposed_audit(net, d):
    """Audit single-cell transitions even when no complete reference table exists."""
    net.eval()
    refined = refinement.refine_batch(d)
    ix = refined["old"]
    lo, hi = net(d)
    delta = joint.decision(d, lo, hi)
    new_lo, new_hi = net(refined)
    batch = dict(refined, valid=t.ones(len(ix), dtype=t.bool))
    next_delta = joint.decision(batch, new_lo, new_hi)
    single = _retention(delta[ix].numpy(), d["lo"][ix].numpy(), next_delta.numpy(),
                        refined["lo"].numpy(), refined["hi"].numpy())
    if d["known"].any():
        audit = refinement.audit(net, d, refined)
    else:
        # Natural releases have no observed full cycle. Do not evaluate the point
        # response at NaN or substitute a completion for an unpublished cell.
        expansion = t.maximum(lo[ix] - new_lo, new_hi - hi[ix])
        audit = dict(compatible=int(d["valid"].sum()), strict=int((delta.abs() > TOL).sum()),
                     reversals=0, erasures=0, inside_retractions=0, out_of_box=0,
                     non_nested=int((expansion > TOL).sum()),
                     largest_expansion=max(0., float(expansion.max())) if len(ix) else 0.,
                     incompatible=refined["incompatible"], admissible=len(ix))
    return dict(audit, unknown=int(((delta.abs() > TOL) & ~d["known"]).sum()), single_cell=single)


@t.no_grad()
def sequences(net, d):
    """v04 E6's disclosure sequences beyond the single-cell refinements: "a fixed row-major sequence, its
    reverse, and full disclosure", each step checked against the step before it.

    For every compatible case with hidden compatible answers, the answers are revealed one cell at a time in
    row-major order, in the reverse order, and all at once. At each step the cycle interval and the fitted
    response range must nest inside the previous step's, and an issued strict correction must keep its sign.
    A step that turns an inside-box case infeasible is counted; it ends that case's sequence.
    """
    net.eval()
    lo, hi = net(d)
    initial = joint.decision(d, lo, hi).numpy()
    hidden = np.isnan(d["shown"]) & np.isfinite(d["actual"])
    cases = np.nonzero(d["valid"].numpy() & hidden.reshape(len(hidden), -1).any(1))[0]
    inside = d["inside"].numpy()
    out = {}
    for name in SEQUENCES:
        cells = [[tuple(c) for c in np.argwhere(hidden[i])] for i in cases]
        orders = ([[c] for c in row] for row in cells) if name == "row-major" else \
            ([[c] for c in reversed(row)] for row in cells) if name == "reverse" else ([row] for row in cells)
        orders = list(map(list, orders))
        counts = dict(cases=len(cases), steps=0, infeasible=0, infeasible_inside=0, cycle_non_nested=0,
                      non_nested=0, strict_checked=0, reversals=0, erasures=0, cycle_lost_signs=0, lost_signs=0)
        previous_delta = initial[cases].copy()
        visible = d["shown"][cases].copy()
        prev = [d["lo"].numpy()[cases].copy(), d["hi"].numpy()[cases].copy(),
                lo.numpy()[cases].copy(), hi.numpy()[cases].copy()]
        alive = np.ones(len(cases), dtype=bool)
        for step in range(max((len(o) for o in orders), default=0)):
            sub = np.array([j for j in range(len(cases)) if alive[j] and step < len(orders[j])], dtype=int)
            if not len(sub):
                break
            for j in sub:
                for r, c in orders[j][step]:
                    visible[j, r, c] = d["actual"][cases[j], r, c]
            idx = cases[sub]
            c_lo, c_hi, ok = bottleneck.interval(visible[sub], *[x[idx] for x in d["box"]])
            counts["steps"] += len(sub)
            counts["infeasible"] += int((~ok).sum())
            counts["infeasible_inside"] += int((~ok & inside[idx]).sum())
            alive[sub[~ok]] = False
            sub, c_lo, c_hi = sub[ok], c_lo[ok], c_hi[ok]
            if not len(sub):
                continue
            batch = dict(x=d["x"], country=d["country"], index=d["index"][cases[sub]], lo=t.tensor(c_lo),
                         hi=t.tensor(c_hi), valid=t.ones(len(sub), dtype=t.bool))
            response = net(batch)
            delta = joint.decision(batch, *response).numpy()
            r_lo, r_hi = (v.numpy() for v in response)
            counts["cycle_non_nested"] += int(((c_lo < prev[0][sub] - TOL) | (c_hi > prev[1][sub] + TOL)).sum())
            counts["non_nested"] += int(((r_lo < prev[2][sub] - TOL) | (r_hi > prev[3][sub] + TOL)).sum())
            for key, count in _retention(previous_delta[sub], prev[0][sub], delta, c_lo, c_hi).items():
                counts[key] += count
            previous_delta[sub] = delta
            for k, value in enumerate((c_lo, c_hi, r_lo, r_hi)):
                prev[k][sub] = value
        out[name] = counts
    return out


@t.no_grad()
def fitted_storage(net, d):
    """v04 E6 storage balance on a fitted network: |H(z') - H(z) - (-m'Dm + m'u)| at each compatible case's
    cycle bounds and midpoint, with the network's own state, supply, dissipation and skew gain."""
    net.eval()
    eligible = d["valid"].numpy()
    if not eligible.any():
        return 0.0, 0
    state, drive, _, decay, offset, gain = (v[d["index"]][eligible] for v in net.context(d))
    low, high = d["lo"][eligible], d["hi"][eligible]
    worst = max(float(refinement.storage_residual(k, state, drive, decay, offset, gain).max())
                for k in (low, high, (low + high) / 2))
    return worst, int(eligible.sum())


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
    base = dict(compatible=int(masked["feasible"].sum()), out_of_box=None, storage_error=None, reasons=reasons,
                inside_retractions=None)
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
    toy, _, _ = linked.witness(ctx)
    m = len(ctx["masks"])
    check = experiments.direct_check()
    state, drive, _, decay, offset, gain = check["system"]
    seeded = max(float(refinement.storage_residual(k, state, drive, decay, offset, gain).max())
                 for k in (check["lo"], check["hi"], (check["lo"] + check["hi"]) / 2))
    rows, logs, pictures = [], [], []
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
                    if stratum == "primary":
                        picture = illustrate(fitted[0], d, encoder, seed)
                        case = disclosure(fitted[0], toy, 0, "jury witness")
                        picture["cases"].append(dict(case, quarter="synthetic Q1"))
                        pictures.append(picture)
                    audit = _proposed_audit(fitted[0], d)
                    reasons = _reasons(d["shown"], *d["box"], ~d["valid"].numpy())
                    storage, cases = fitted_storage(fitted[0], d)
                    rows.append(dict(common, method="Re-encoded proposed model", storage_error=storage,
                                     storage_cases=cases, sequences=sequences(fitted[0], d),
                                     reasons=reasons, **audit))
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
            if method == "Re-encoded proposed model":
                total["inside_retractions"] = sum(r["inside_retractions"] for r in mine)
                total["unknown"] = sum(r["unknown"] for r in mine)
                total["single_cell"] = {k: sum(r["single_cell"][k] for r in mine) for k in mine[0]["single_cell"]}
                total["sequences"] = {name: {k: sum(r["sequences"][name][k] for r in mine)
                                             for k in mine[0]["sequences"][name]} for name in SEQUENCES}
            expansions = [r["largest_expansion"] for r in mine if r.get("largest_expansion") is not None]
            storages = [r["storage_error"] for r in mine if r.get("storage_error") is not None]
            report.append(dict(method=method, stratum=stratum, fits=len(mine), **total,
                               largest_expansion=max(expansions) if expansions else None,
                               storage_error=max(storages) if storages else None))
    w = witnesses()
    proposed = [r for r in rows if r["method"] == "Re-encoded proposed model"]
    summary = dict(experiment="E6", scale=scale["label"], fits=sum(r["status"] == "ok" for r in record.record["runs"]),
                   failed_fits=sum(r["status"] == "failed" for r in record.record["runs"]),
                   proposed_non_nested=sum(r["non_nested"] for r in proposed),
                   proposed_strict=sum(r["strict"] for r in proposed),
                   proposed_reversals=sum(r["reversals"] for r in proposed),
                   proposed_erasures=sum(r["erasures"] for r in proposed),
                   proposed_inside_retractions=sum(r["inside_retractions"] for r in proposed),
                   closed_form_vs_direct_pp=check["gap"],
                   storage_error=max([r["storage_error"] for r in proposed] or [0.0]),
                   storage_error_seeded_systems=seeded,
                   witnesses_gate=bool(w["wide_tie"] and w["narrow_separates"] and w["interior_extremum"]
                                       and w["identity_zero"]))
    # v04 E6: "Count any violation of interval nesting, structural-map invariance or either retained strict
    # sign within the verified set"; absolute response and storage discrepancies "at most 1e-9".
    summary["gates"] = dict(
        non_nested=summary["proposed_non_nested"] == 0,
        strict_issued=any(c["strict_checked"] > 0 for r in proposed
                          for c in (r["single_cell"], *r["sequences"].values())),
        single_cell=all(r["single_cell"]["lost_signs"] == 0 for r in proposed),
        inside_retractions=summary["proposed_inside_retractions"] == 0,
        sequences=all(c["non_nested"] == 0 and c["lost_signs"] == 0 and c["cycle_non_nested"] == 0
                      and c["infeasible_inside"] == 0 for r in proposed for c in r["sequences"].values()),
        closed_form_vs_direct=check["gap"] <= TOL, storage=summary["storage_error"] <= TOL
        and seeded <= TOL, witnesses=summary["witnesses_gate"])
    summary["gate"] = all(summary["gates"].values())
    experiments.publish(out / "tables/audit.json", rows)
    experiments.publish(out / "tables/report.json", report)
    experiments.publish(out / "tables/witnesses.json", w)
    experiments.publish(out / "illustrative/disclosures.json", dict(fits=pictures, interior_extremum=interior_curve()))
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
