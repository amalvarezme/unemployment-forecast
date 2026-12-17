"""Local proof-of-concept computations for E5 to E9 (protocol v04).

Each `eN` function calls the method modules, writes its records under the
given output folder and returns the summary it wrote. Nothing is scored for a
claim here: the records are the proof-of-concept measurements, and a verdict
column is only ever filled by `Unemployment_Forecast.evaluation`.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import torch as t

from Unemployment_Forecast import (accounting, baselines, bottleneck, cayley, evaluation, joint,
                                   monthly, oracle, refinement, releases, retraction)

from . import fixtures

t.set_default_dtype(t.float64)
t.set_num_threads(1)

REPO = Path(__file__).resolve().parents[2]
PRODUCT = REPO / "Unemployment-Forecast"
POC = dict(label="pilot", stride=7, seeds=(801, 802, 803), epochs=24, reps=evaluation.REPETITIONS, per_seed=100)
#: Protocol v04 scale: every window, linked seeds 801-803 and national seeds 801-805 (a separate key, so
#: E9 never takes the linked seeds), 10000 resamples at seed 1732, every generated E5 box.
FULL = dict(label="full", stride=1, seeds=(801, 802, 803), national_seeds=(801, 802, 803, 804, 805), epochs=24,
            reps=evaluation.REPETITIONS, per_seed=fixtures.CASES_PER_SEED)
ENCODERS = ("gru", "attention")


def publish(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1, sort_keys=True, default=float, allow_nan=False) + "\n")


def _scale(scale):
    return {**POC, **(scale or {})}


def _finite(value):
    return float(value) if np.isfinite(value) else None


# ------------------------------------------------------------------------------- E5
def score_case(case):
    """One E5 row: the exact rational oracle, the sharp solver and the outer box on the same box."""
    visible = [[None if np.isnan(v) else v for v in r] for r in case["visible"].tolist()]
    start = time.perf_counter()
    exact = oracle.solve(visible, case["lower"].tolist(), case["upper"].tolist(), case["totals"].tolist())
    spent = time.perf_counter() - start
    args = (case["visible"][None], case["lower"][None], case["upper"][None], case["totals"][None])
    low, high, feasible = (np.asarray(x)[0] for x in bottleneck.interval(*args))
    outer_low, outer_high = (np.asarray(x)[0] for x in bottleneck.outer_interval(*args))
    agree = bool(feasible) == bool(exact["feasible"])
    miss = max(abs(float(exact["low"]) - low), abs(float(exact["high"]) - high)) if exact["feasible"] and agree else 0.0
    return dict(case=case["name"], feasible=bool(exact["feasible"]), solver_feasible=bool(feasible),
                oracle_low=float(exact["low"]), oracle_high=float(exact["high"]),
                solver_low=float(low), solver_high=float(high),
                outer_width=float(outer_high - outer_low), joint_width=float(high - low),
                residual=float(miss), contained=bool(outer_low - 1e-9 <= low and high <= outer_high + 1e-9),
                certified=int(exact["certified"]), programs=int(exact["programs"]), runtime=spent)


def e5(out, scale=None):
    """Sharp interval against the independent exact rational oracle, plus the outer box."""
    scale = _scale(scale)
    cases, digest = fixtures.e5_cases()
    keep = [c for c in cases if not c["name"].startswith("seed")]
    for seed in fixtures.GENERATOR_SEEDS:
        mine = [c for c in cases if c["name"].startswith(f"seed{seed}-")]
        for kind in sorted({c["name"].split("-")[1] for c in mine}):
            keep += [c for c in mine if c["name"].split("-")[1] == kind][:scale["per_seed"]]
    rows, worst = [], 0.0
    for case in keep:
        row = score_case(case)
        worst = max(worst, row["residual"])
        rows.append(row)
    summary = dict(experiment="E5", scale=scale["label"], cases=len(rows), checksum=digest,
                   max_endpoint_discrepancy_pp=worst, false_feasibility=sum(r["feasible"] != r["solver_feasible"] for r in rows),
                   outside_outer_box=sum(not r["contained"] for r in rows if r["feasible"]),
                   # oracle.solve raises unless both returned optima carry a checked witness and
                   # matching primal and dual values; `certified < programs` only counts empty regions.
                   all_certified=all(r["certified"] > 0 for r in rows if r["feasible"]),
                   gate=bool(worst <= 1e-9 and not any(r["feasible"] != r["solver_feasible"] for r in rows)))
    publish(Path(out) / "tables/cases.json", rows)
    publish(Path(out) / "summary.json", summary)
    return summary


# ------------------------------------------------------------------------------- shared linked panel
def panel(source=None, scale=None):
    scale = _scale(scale)
    clean, partial = releases.load(source)
    parts = releases.windows(clean, partial)
    band = joint.calibrate(clean)
    keys = {k: v[::scale["stride"]] if k == "test" else v for k, v in parts.items()}
    return clean, partial, keys, band


def _linked_series(clean, country):
    return {q: (releases.linked_rates(t.tensor(clean[c, q])).numpy(), False)
            for (c, q) in clean if c == country}


def ols_forecasts(clean, keys, period=4, min_length=8):
    """Observable OLS U forecast per (country, origin); None where the origin lacks the
    required uninterrupted history, so the window is absent for OLS rather than zero."""
    out = {}
    for country, q in keys:
        try:
            out[country, q] = float(baselines.lagged_ols(_linked_series(clean, country), q, period,
                                                         min_length=min_length)[2])
        except ValueError:
            out[country, q] = None
    return out


# ------------------------------------------------------------------------------- E6
def direct_check(n=200, seed=9201):
    """Closed-form response range (Eq. 5) against the direct midpoint solve on seeded random systems."""
    rng = np.random.default_rng(seed)
    system = (t.tensor(rng.normal(size=(n, 2))), t.tensor(rng.normal(size=(n, 2))), t.tensor(rng.normal(size=(n, 2))),
              t.tensor(rng.uniform(.1, 2, (n, 2))), t.tensor(rng.normal(size=n)), t.tensor(rng.uniform(.2, 2, n)))
    lo = t.tensor(rng.uniform(-2, 0, n))
    hi = lo + t.tensor(rng.uniform(.1, 3, n))
    low, high = cayley.envelope(lo, hi, *system)
    direct = refinement.direct_range(lo, hi, system)
    gap = float(max((direct[0] - low).abs().max(), (direct[1] - high).abs().max()))
    return dict(gap=gap, system=system, lo=lo, hi=hi)


def e6(out, source=None, scale=None):
    """Nested disclosure: refinement audit and the direct midpoint solve against the closed form."""
    scale = _scale(scale)
    clean, partial, keys, band = panel(source, scale)
    train = joint.data(clean, partial, keys["train"], "fit", band)
    val = joint.data(clean, partial, keys["val"], "partial", band)
    test = joint.data(clean, partial, keys["test"], "partial", band)
    rows = []
    for encoder in ENCODERS:
        for seed in scale["seeds"]:
            net, chosen = joint.fit(train, val, encoder, "joint", seed, scale["epochs"])
            rows.append(dict(encoder=encoder, seed=seed, selected=chosen, **refinement.audit(net, test)))
    gap = direct_check()["gap"]
    summary = dict(experiment="E6", scale=scale["label"], fits=len(rows), non_nested=sum(r["non_nested"] for r in rows),
                   reversals=sum(r["reversals"] for r in rows), erasures=sum(r["erasures"] for r in rows),
                   strict=sum(r["strict"] for r in rows), inside_retractions=sum(r["inside_retractions"] for r in rows),
                   closed_form_vs_direct_pp=gap, gate=bool(sum(r["non_nested"] for r in rows) == 0 and gap <= 1e-6))
    publish(Path(out) / "tables/audit.json", rows)
    publish(Path(out) / "summary.json", summary)
    return summary


# ------------------------------------------------------------------------------- E7
def _rows(d, correction, effect):
    m = len(d["keys"]) // len({k for k in d["keys"]})
    return [(d["keys"][i][0], i % m, float(correction[i]), None if np.isnan(effect[i]) else float(effect[i]))
            for i in range(len(d["keys"]))]


def _by_date(d, rows):
    dates = {}
    for key, row in zip(d["keys"], rows):
        dates.setdefault(key[1], []).append(row)
    return dates


def e7(out, source=None, scale=None):
    """Matched retraction against v3 and U MAE against OLS, per encoder; family H with Holm."""
    scale = _scale(scale)
    clean, partial, keys, band = panel(source, scale)
    masks = releases.bank(partial)
    jt, jv = (joint.data(clean, partial, keys[k], m, band) for k, m in (("train", "fit"), ("val", "partial")))
    jtest = joint.data(clean, partial, keys["test"], "partial", band)
    # v3 anchor: coefficients fitted on the training partition only, then frozen for validation and test.
    bt = baselines.build(clean, partial, keys["train"], masks, "mixed")
    baselines.anchor(bt, bt["y"])
    bt["base"] = baselines.anchor(bt, beta=bt["beta"])
    bv, btest = (baselines.build(clean, partial, keys[k], masks, m, beta=bt["beta"])
                 for k, m in (("val", "partial"), ("test", "partial")))
    # MAE non-inferiority is scored on the common windows where OLS is eligible (v04 E7).
    ols = ols_forecasts(clean, keys["test"])
    tests, tables = {}, []
    for encoder in ENCODERS:
        num_new, num_old, quota, dates_out = {}, {}, {}, None
        mae_new, mae_ols = [], []
        for seed in scale["seeds"]:
            net, _ = joint.fit(jt, jv, encoder, "joint", seed, scale["epochs"])
            with t.no_grad():
                lo, hi = net(jtest)
                delta = joint.decision(jtest, lo, hi)
                effect = net(jtest, jtest["truth"])
            new_rows = _rows(jtest, delta.numpy(), effect.numpy())
            old_net, _ = baselines.train(bt, bv, encoder, "ph", seed)
            shift = baselines.shifts(old_net, btest)
            old_rows = _rows(btest, np.where(shift["active"], shift["effect"], 0.), shift["frozen_shift"])
            new_by, old_by = _by_date(jtest, new_rows), _by_date(btest, old_rows)
            for date in sorted(new_by):
                c = retraction.compare(old_by[date], new_by[date])
                num_new[date] = num_new.get(date, 0) + c["new_retracted_high"]
                num_old[date] = num_old.get(date, 0) + c["old_retracted_low"]
                quota[date] = quota.get(date, 0) + c["quota"]
            err = (jtest["base"][:, 2] + delta - jtest["y"][:, 2]).abs().numpy()
            for i, (country, q) in enumerate(jtest["keys"]):
                if ols.get((country, q)) is None:
                    continue
                mae_new.append((q, country, seed, i, float(err[i])))
                mae_ols.append((q, country, seed, i, abs(ols[country, q] - float(jtest["y"][i, 2]))))
        dates = sorted(quota)
        a, b, c = (np.array([x[d] for d in dates], dtype=float) for x in (num_new, num_old, quota))

        def rate(ix, a=a, b=b, c=c):
            total = c[ix].sum(-1)
            return np.where(total > 0, (a[ix].sum(-1) - b[ix].sum(-1)) / np.where(total > 0, total, 1), np.nan)

        tests[f"H6-risk-{encoder.upper() if encoder == 'gru' else encoder}"] = evaluation.paired_test(
            np.zeros(len(dates)), 0.0, block=evaluation.BLOCK_QUARTERS, reps=scale["reps"],
            seed=evaluation.SEED, statistic=rate)
        _, new_loss = evaluation.aggregate(*zip(*mae_new))[0], evaluation.aggregate(*zip(*mae_new))[1]
        _, ols_loss = evaluation.aggregate(*zip(*mae_ols))[0], evaluation.aggregate(*zip(*mae_ols))[1]
        tests[f"H6-MAE-{encoder.upper() if encoder == 'gru' else encoder}"] = evaluation.paired_test(
            new_loss - ols_loss, evaluation.MARGIN, block=evaluation.BLOCK_QUARTERS, reps=scale["reps"], seed=evaluation.SEED)
        tables.append(dict(encoder=encoder, dates=len(dates), matched=int(c.sum()),
                           ols_windows=sum(v is not None for v in ols.values()),
                           ols_absent=sum(v is None for v in ols.values()),
                           new_retracted=float(a.sum()), old_retracted=float(b.sum())))
    rows = evaluation.family(tests)
    summary = dict(experiment="E7", scale=scale["label"], family="H", comparisons=len(rows),
                   ols_windows=sum(v is not None for v in ols.values()),
                   ols_absent=sum(v is None for v in ols.values()),
                   verdicts={r["comparison"]: r["verdict"] for r in rows}, reps=scale["reps"], seed=evaluation.SEED)
    publish(Path(out) / "tables/inference.json", rows)
    publish(Path(out) / "tables/counts.json", tables)
    publish(Path(out) / "summary.json", summary)
    return summary


# ------------------------------------------------------------------------------- E8
def expand(d):
    """One row per (key, mask): history and country repeated to match the masked releases."""
    index = d["index"]
    return dict(d, x=d["x"][index], country=d["country"][index])



def e8(out, source=None, scale=None):
    """Free, exact and fixed-U training with post-hoc projection; family J on the linked panel."""
    scale = _scale(scale)
    clean, partial, keys, band = panel(source, scale)
    tr, va, te = (expand(joint.data(clean, partial, keys[k], m, band)) for k, m in
                  (("train", "fit"), ("val", "partial"), ("test", "partial")))
    countries = len(joint.IDS)
    tests, logs = {}, []
    y = te["y"].numpy()
    for encoder in ENCODERS:
        pred = {}
        for seed in scale["seeds"]:
            for arm in accounting.ARMS:
                net, chosen, log = accounting.fit(tr, va, encoder, arm, seed, countries, scale["epochs"])
                logs += [dict(encoder=encoder, arm=arm, seed=seed, **row) for row in log]
                with t.no_grad():
                    pred.setdefault(arm, []).append(accounting.forecast(net, te, arm).numpy())
            free = pred["free"][-1]
            pred.setdefault("post", []).append(accounting.reconcile(free))
        dates = [k[1] for k in te["keys"]]
        names = [k[0] for k in te["keys"]]

        def losses(method, column):
            rows = [(d, c, s, i, float(v)) for s, matrix in enumerate(pred[method])
                    for i, (d, c, v) in enumerate(zip(dates, names, np.abs(matrix[:, column] - y[:, column])))]
            return evaluation.aggregate(*zip(*rows))[1]

        def violations(method):
            rows = [(d, c, s, i, float(v)) for s, matrix in enumerate(pred[method])
                    for i, (d, c, v) in enumerate(zip(dates, names, accounting.gap(matrix) > accounting.TOLERANCE))]
            return evaluation.aggregate(*zip(*rows))[1]

        label = encoder.upper() if encoder == "gru" else encoder
        run = lambda diff, b: evaluation.paired_test(diff, b, block=evaluation.BLOCK_QUARTERS,
                                                     reps=scale["reps"], seed=evaluation.SEED)
        tests[f"J1-{label}-violation-vs-free"] = run(violations("exact") - violations("free"), 0.0)
        for rival in ("free", "post"):
            tests[f"J1-{label}-MAE-U-vs-{rival}"] = run(losses("exact", 2) - losses(rival, 2), evaluation.MARGIN)
    rows = evaluation.family(tests)
    summary = dict(experiment="E8", scale=scale["label"], family="J", comparisons=len(rows),
                   exact_violation_share=float(np.mean([accounting.violation_share(m) for m in pred["exact"]])),
                   free_violation_share=float(np.mean([accounting.violation_share(m) for m in pred["free"]])),
                   verdicts={r["comparison"]: r["verdict"] for r in rows}, reps=scale["reps"])
    publish(Path(out) / "tables/inference.json", rows)
    publish(Path(out) / "tables/logs.json", logs)
    publish(Path(out) / "summary.json", summary)
    return summary


# ------------------------------------------------------------------------------- E9
def e9(out, raw=None, context=None, scale=None):
    """Colombian monthly: free and exact networks, post-processing and references."""
    scale = _scale(scale)
    z = monthly.series(raw)
    ctx = monthly.quarterly_context(context)
    result = monthly.run(z, ctx, seeds=scale.get("national_seeds", scale["seeds"]), epochs=min(scale["epochs"], monthly.SETTINGS["epochs"]) if scale.get("cap") else monthly.SETTINGS["epochs"])
    scores = monthly.score(result["forecasts"], result["y"])
    forecasts, y = result["forecasts"], result["y"]
    tests = {}
    block = evaluation.BLOCK_MONTHS

    def per_month(method, column):
        return np.mean([np.abs(m[:, column] - y[:, column]) for m in forecasts[method]], axis=0)

    for rival in ("free", "post"):
        tests[f"J2-network-MAE-U-vs-{rival}"] = evaluation.paired_test(
            per_month("exact", 2) - per_month(rival, 2), evaluation.MARGIN, block=block,
            reps=scale["reps"], seed=evaluation.SEED)
    tests["J2-protected-vs-regression"] = evaluation.paired_test(
        per_month("protected", 2) - per_month("regression", 2), evaluation.MARGIN, block=block,
        reps=scale["reps"], seed=evaluation.SEED)
    rows = evaluation.family(tests)
    summary = dict(experiment="E9", scale=scale["label"], family="J", months=len(result["months"]),
                   verdicts={r["comparison"]: r["verdict"] for r in rows}, reps=scale["reps"],
                   mae_u={s["method"]: s["mae_u"] for s in scores})
    publish(Path(out) / "tables/scores.json", scores)
    publish(Path(out) / "tables/inference.json", rows)
    publish(Path(out) / "tables/logs.json", result["logs"])
    publish(Path(out) / "summary.json", summary)
    return summary


def host():
    return dict(python=platform.python_version(), torch=t.__version__, numpy=np.__version__, device="cpu")
