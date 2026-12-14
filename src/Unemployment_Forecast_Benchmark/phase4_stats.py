"""Paired exploratory reporting for Phase 4 and E4, separate from H1–H3."""

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v03.md",
    "sections": ["E1", "E2", "E3", "E4"],
    "experiments": ["E1", "E2", "E3", "E4"],
    "invariants": ["fixed_families_no_imputed_evidence", "block_signs_and_distinct_holm_families",
                   "real_bartlett_dependence_and_full_control_screen"],
}

from collections import defaultdict
from fractions import Fraction
from itertools import product
import math
from statistics import fmean

import numpy as np


LEADS = (1, 3, 6, 9, 12)
ORIGINS = tuple(f"{2014+i//12}-{1+i%12:02}" for i in range(84))
BLOCKS = tuple(range(20))
PORTS = ("port1", "port2", "port3")
SCENARIOS = tuple(product(("level", "seasonal"), ("hold", "decay3", "mean")))
REFERENCES = ("persistence", "seasonal", "arima")
EXTRA = ("single", "mc", "hybrid", "mc6", "hybrid6")


def _focal(arm, method="de"):
    return (arm, "seasonal", "decay3", method)


PHASE_CONTROLS = tuple((arm, *scenario, "de") for arm in ("a", "b", "ols") for scenario in SCENARIOS)
PHASE_CONTROLS += tuple((arm, "reference", "reference", "de") for arm in REFERENCES)
E4_CONTROLS = PHASE_CONTROLS + tuple(_focal(a, m) for a in ("a", "b") for m in EXTRA)


def _mean(values):
    values = list(values)
    if not values or any(v is None or not math.isfinite(v) for v in values):
        return None
    return fmean(values)


def _rms(values):
    mse = _mean(None if v is None else v*v for v in values)
    return None if mse is None else math.sqrt(mse)


def _margin(label, forecasts, controls, units):
    """Only compare configurations on common, complete support, even at zero."""
    common = set(units).intersection(forecasts, *controls.values())
    common = sorted(u for u in common if forecasts[u] is not None
                    and all(c[u] is not None for c in controls.values()))
    row = dict(label, n=len(common), mae=None, best_control=None, control_mae=None,
               gap=None, passes=None, reason="incomplete matched support")
    if not common:
        return row
    def loss(series):
        return sum(Fraction(str(series[i])) for i in common) / len(common)
    own = loss(forecasts)
    best, name = min((loss(series), name) for name, series in controls.items())
    row.update(mae=float(own), control_mae=float(best), best_control=name, gap=float(own-best))
    if len(common) == len(units):
        row.update(passes=20*own <= 21*best, reason=None if 20*own <= 21*best else "MAE above 105%")
    return row


def _real_metrics(panel, lead, tables):
    def losses(config):
        return {i: r["mae"] for i, r in panel.get(config, {}).items()}

    for config, records in sorted(panel.items()):
        arm, mode, path, method = config
        rows = list(records.values())
        error = list(losses(config).values())
        label = dict(domain="colombia", lead=lead, arm=arm, mode=mode, path=path, method=method)
        tables["metrics"].append(dict(label, n=len(rows), mae=_mean(error), rmse=_rms(error),
            mase=_mean(r["mae"]/r["scale"] if r.get("scale") and r["scale"] > 0 else None for r in rows),
            crps=_mean(r.get("crps") for r in rows), cost_seconds=_mean(r.get("cost_seconds") for r in rows)))
        if config == _focal(arm, method) and arm in ("ph", "a", "b"):
            tables["intervals"].extend(_intervals(label, rows))

    margins = {}
    for family, candidates, controls in (
        ("phase4", [("ph", *s, "de") for s in SCENARIOS], PHASE_CONTROLS),
        ("e4", [_focal("ph", m) for m in EXTRA], E4_CONTROLS),
    ):
        control_values = {"/".join(c): losses(c) for c in controls}
        for config in candidates:
            arm, mode, path, method = config
            label = dict(domain="colombia", family=family, lead=lead, arm=arm,
                         mode=mode, path=path, method=method)
            margin = _margin(label, losses(config), control_values, ORIGINS)
            tables["margins"].append(margin)
            margins[config] = margin["passes"]
    return margins


def _intervals(label, rows):
    """Paired dates for coverage; empty/whole-line are not finite widths or scores."""
    for level in (80, 95):
        raw, calibrated = [], []
        for r in rows:
            bands = r.get("raw_intervals", {}).get(str(level))
            item = r.get("calibrated", {}).get(str(level), {})
            if not bands or item.get("status") not in ("finite", "empty", "unbounded"):
                continue
            lo, hi = bands
            if not all(v is not None and math.isfinite(v) for v in bands) or lo > hi:
                continue
            y = r["target"]
            raw.append(dict(status="finite", covered=lo <= y <= hi, width=hi-lo,
                            target=y, lower=lo, upper=hi))
            calibrated.append(item)
        if raw:
            from Unemployment_Forecast.uncertainty import interval_score
            scores = interval_score(*([r[k] for r in raw] for k in ("target", "lower", "upper")),
                                    level=level/100)
            for item, score in zip(raw, scores, strict=True):
                item["score"] = float(score)
        for name, pairs in (("raw", raw), ("calibrated", calibrated)):
            finite = [p for p in pairs if p["status"] == "finite"]
            yield dict(label, level=level, calibration=name, total=len(rows), n=len(pairs),
                coverage=_mean(p["covered"] for p in pairs), finite_n=len(finite),
                finite_coverage=_mean(p["covered"] for p in finite),
                width=_mean(p["width"] for p in finite), score=_mean(p["score"] for p in finite),
                empty_rate=sum(p["status"] == "empty" for p in pairs)/len(rows),
                unbounded_rate=sum(p["status"] == "unbounded" for p in pairs)/len(rows),
                unsupported_rate=(len(rows)-len(pairs))/len(rows),
                warmup=sum(r.get("calibrated", {}).get(str(level), {}).get("status")
                           == "not_estimable" for r in rows),
                invalid_scale=sum(r.get("calibrated", {}).get(str(level), {}).get("status")
                                  == "invalid_scale" for r in rows))


def _sim_metrics(panel, lead, tables):
    margins = {}
    controls = {arm: {i: r.get(arm+"_mae") for i, r in panel.items()} for arm in ("ols", "persistence")}
    for arm, method in [("ph", m) for m in ("de", *EXTRA)] + [(a, "de") for a in controls]:
        prefix = arm if method == "de" else method
        def field(row, key):
            detail = row.get("methods", {}).get(method, {}) if arm == "ph" else {}
            return row.get(prefix+"_"+key, detail.get(key))

        label = dict(domain="synthetic", arm=arm, method=method, lead=lead)
        losses = {i: field(r, "mae") for i, r in panel.items()}
        rows = list(panel.values())
        if any(v is not None for v in losses.values()):
            tables["metrics"].append(dict(label, n=len(rows), mae=_mean(losses.values()),
                rmse=_rms(field(r, "rmse") for r in rows), shap_mae=_mean(field(r, "shap_mae") for r in rows),
                cost_seconds=_mean(field(r, "cost_seconds") for r in rows),
                coverage=_mean(r.get("methods", {}).get(method, {}).get("coverage") for r in rows)
                if arm == "ph" else None))
        if arm == "ph":
            margin = _margin(dict(label, family="phase4" if method == "de" else "e4"),
                             losses, controls, BLOCKS)
            tables["margins"].append(margin)
            margins[method] = margin["passes"]
    return margins


def _descriptive(metrics):
    """Unadjusted factorial and six-path contrasts on identical, complete units only."""
    groups = defaultdict(dict)
    for r in metrics:
        if r["arm"] in ("ph", "a", "b") and r.get("path", "decay3") == "decay3" and (
                r.get("mode", "seasonal") == "seasonal"):
            groups[r["domain"], r["lead"], r["arm"]][r["method"]] = r
    contrasts = {
        "dropout": dict(hybrid=.5, mc=.5, single=-.5, de=-.5),
        "ensemble": dict(hybrid=.5, de=.5, single=-.5, mc=-.5),
        "interaction": dict(hybrid=1, single=1, mc=-1, de=-1),
        "hybrid-de": dict(hybrid=1, de=-1),
        "mc6-de": dict(mc6=1, de=-1),
        "hybrid6-de": dict(hybrid6=1, de=-1),
    }
    for (domain, lead, arm), methods in sorted(groups.items()):
        real = domain == "colombia"
        for name, weights in contrasts.items():
            n = 84 if real else 20
            complete = all(methods.get(m, {}).get("n") == n for m in weights)
            row = dict(domain=domain, lead=lead, arm=arm, contrast=name, complete=complete)
            for metric in ("mae", "crps" if real else "shap_mae", "cost_seconds"):
                row[metric] = None
                if complete and all(methods[m].get(metric) is not None for m in weights):
                    row[metric] = math.fsum(methods[m][metric]*w for m, w in weights.items())
            yield row


def _frontier(metrics):
    """Only compare like objectives within the same lead and domain."""
    for row in metrics:
        real = row["domain"] == "colombia"
        fields = ("mae", "cost_seconds") if real else ("mae", "shap_mae", "coverage", "cost_seconds")

        def incremental(item):
            return real and item['method'] not in ('de', 'hybrid')

        def vector(item):
            if incremental(item):
                return None
            if item["n"] != (84 if real else 20) or any(item.get(k) is None for k in fields):
                return None
            return [(-1 if k == "coverage" else 1)*item[k] for k in fields]

        point = vector(row)
        frontier = None
        if point is not None:
            rivals = (vector(r) for r in metrics if r["domain"] == row["domain"] and r["lead"] == row["lead"])
            frontier = not any(v and v != point and all(x <= y for x, y in zip(v, point)) for v in rivals)
        yield dict(row, objectives=list(fields), frontier=frontier,
                   cost_basis=('incremental_only' if incremental(row) else
                               'amortized' if real else 'inference_allocation'))


def _draws(real, seed, repetitions):
    if not real:
        return {1: np.random.default_rng(seed).integers(20, size=(repetitions, 20))}
    samples = {}
    for k in (12, 6, 18):
        starts = np.random.default_rng(seed).integers(85-k, size=(repetitions, math.ceil(84/k)))
        samples[k] = (starts[..., None]+np.arange(k)).reshape(repetitions, -1)[:, :84]
    return samples


def _ci(values, draws, *, median=False):
    sample = np.asarray(values)[draws]
    stats = np.median(sample, axis=1) if median else sample.mean(axis=1)
    low, high = np.percentile(stats, [2.5, 97.5])
    return dict(ci_low=float(low), ci_high=float(high))


def _slot(lead, contrast, real, e4, sign):
    family = "E4" if e4 else "Phase4"
    domain = "colombia" if real else "synthetic"
    definitions = {"crps": "hybrid - de CRPS", "risk": "hybrid - de matched risk",
                   "shap": "ols - ph output Shapley MAE", "consensus": "magnitude - consensus risk"}
    if contrast in PORTS:
        definition = "separate - unanimity recovery"
    elif contrast in definitions:
        definition = definitions[contrast]
    else:
        control = contrast.removeprefix("ph-")
        definition = f"ph - {control} absolute loss" if real else f"{control} - ph MAE"
    return dict(experiment="E4" if e4 else "E1" if real else "E3" if contrast in PORTS else "E2",
        family=family, lead=lead, contrast=contrast, domain=domain,
        definition=definition,
        comparison=f"{family}:{domain}:h{lead}:{contrast}",
        unit="origin" if real else "block", favorable="negative" if sign < 0 else "positive",
        effect_size_name=("mean" if real else "median")+" paired difference",
        test="two-sided DM (HLN, Bartlett)" if real else ("two-sided" if e4 else "one-sided")+" exact sign",
        alpha=.05, correction="Holm", statistic=None, p_value=None, p_adjusted=None,
        seed=(940001 if e4 else 930001) + int(not real), effect_size=None,
        ci_low=None, ci_high=None, n=0, ties=[], reason="incomplete matched support")


def _student_tail(t, df):
    """Two-sided Student tail: t = sqrt(df) cot(theta) leaves sin(theta)^(df-1)."""
    nodes, weights = np.polynomial.legendre.leggauss(64)
    def integral(limit):
        return limit * float(weights @ np.sin((nodes+1)*limit/2)**(df-1))
    return integral(math.atan2(math.sqrt(df), abs(t))) / integral(math.pi/2)


def _dm(panel, lead, arm, dependence_ok, row, samples):
    e4 = arm == "hybrid"
    metric = "crps" if e4 else "mae"
    left = panel.get(_focal("ph", "hybrid" if e4 else "de"), {})
    right_key = (arm, "reference", "reference", "de") if arm in REFERENCES else _focal(arm)
    right = panel.get(_focal("ph") if e4 else right_key, {})
    paired = [u for u in ORIGINS if u in left and u in right and
              left[u].get(metric) is not None and right[u].get(metric) is not None]
    delta = np.array([left[i][metric] - right[i][metric] for i in paired])
    row.update(n=len(paired), effect_size=_mean(delta))
    if len(paired) != len(ORIGINS):
        return
    if not all(left[i].get("numerical_ok") is True and right[i].get("numerical_ok") is True
               for i in paired):
        row.update(reason="numerical checks missing or failed")
        return
    if dependence_ok is not True:
        row.update(reason="dependence and stability not approved")
        return
    n = len(paired)
    centered = delta - row["effect_size"]
    lrv = centered @ centered
    for k in range(1, lead):
        lrv += 2*(1-k/lead)*(centered[k:] @ centered[:-k])
    variance = float(lrv)/n**2
    resolution = np.finfo(float).eps * max(max(abs(left[i][metric]), abs(right[i][metric])) for i in paired)
    if not math.isfinite(variance) or variance <= 0 or max(delta)-min(delta) <= resolution:
        row.update(reason="degenerate Bartlett variance")
        return
    hln = math.sqrt((n+1-2*lead+lead*(lead-1)/n)/n)
    t = hln*row["effect_size"]/math.sqrt(variance)
    draws = samples()
    row.update(statistic=t, p_value=_student_tail(t, n-1), reason=None,
               block_length=12, **_ci(delta, draws[12]),
               sensitivity={str(k): _ci(delta, draws[k]) for k in (6, 18)})


def _rate(r, policy, metric):
    group = r.get("ports", {}).get(policy, {}) if policy in PORTS else r.get("policies", {}).get(policy, {})
    if all(group.get(k) is not None for k in ("issued", "eligible", "correct")):
        n, total, good = (group[k] for k in ("issued", "eligible", "correct"))
        if not 0 <= good <= n <= total:
            raise ValueError("inconsistent selection counts")
        if metric == "risk":
            return Fraction(n-good, n) if n else None
        return Fraction(n if metric == "coverage" else good, total) if total else None
    value = group.get(metric, r.get(policy+"_"+metric))
    return None if value is None else Fraction(str(value))


def _selection(panel, lead, policy, samples):
    rates = {k: [_rate(r, policy, k) for r in panel.values()] for k in ("coverage", "risk", "recovery")}
    table = dict(lead=lead, policy=policy, n=len(panel), unsupported_blocks=[],
                 risk_breaches=[], breaches=[], intervals={})
    for i, risk, coverage in zip(panel, rates["risk"], rates["coverage"]):
        if not coverage or risk is None:
            table["unsupported_blocks"].append(i)
        if risk is not None and risk >= Fraction(1, 10):
            table["risk_breaches"].append(i)
    for k, values in rates.items():
        table[k] = _mean(values)
        if len(values) != 20 or table[k] is None:
            continue
        avg = sum(values)/20
        table["intervals"][k] = _ci(list(map(float, values)), samples()[1])
        if k == "risk" and avg >= Fraction(1, 10):
            table["breaches"].append("mean risk >= 10%")
        if k == "recovery" and avg < (Fraction(1, 2) if policy == "consensus" else Fraction(1, 10)):
            table["breaches"].append("recovery below floor")
        if k == "coverage" and policy != "consensus" and avg < Fraction(1, 10):
            table["breaches"].append("coverage below 10%")
    table["complete"] = (len(panel) == 20 and not table["unsupported_blocks"]
                         and all(table[k] is not None for k in rates))
    return table


def _difference(r, name):
    if name in PORTS:
        return r.get(name+"_gain")
    keys = {"ph-ols": ("ols_mae", "ph_mae"), "ph-persistence": ("persistence_mae", "ph_mae"),
            "shap": ("ols_shap_mae", "ph_shap_mae")}
    if name in keys:
        a, b = (r.get(key) for key in keys[name])
    else:
        policies = ("hybrid", "de") if name == "risk" else ("magnitude", "consensus")
        a, b = (_rate(r, p, "risk") for p in policies)
    return None if a is None or b is None else float(a-b)


def _sign(panel, row, samples):
    name = row["contrast"]
    e4 = name == "risk"
    effects = {i: _difference(r, name) for i, r in panel.items()}
    x = [v for v in effects.values() if v is not None]
    ties = [i for i, v in effects.items() if v == 0]
    n = len(x)-len(ties)
    wins = sum(v < 0 if e4 else v > 0 for v in x)
    row.update(n=n, paired=len(x), ties=ties, statistic=wins if n else None,
               block_effects=[effects.get(i) for i in BLOCKS],
               effect_size=float(np.median(x)) if x else None, win_fraction=wins/n if n else None)
    if len(x) != 20:
        return
    if not all(r.get("numerical_ok") is True for r in panel.values()):
        row.update(reason="numerical checks missing or failed")
        return
    if name in ("risk", "consensus"):
        a, b = ("hybrid", "de") if e4 else ("consensus", "magnitude")
        for r in panel.values():
            if e4 and r.get("stability_ok") is not True:
                row.update(reason="sign stability gate missing or failed")
                return
            coverage = _rate(r, a, "coverage")
            policies = r.get("policies", {})
            unmatched = any(policies.get(a, {}).get(k) != policies.get(b, {}).get(k)
                            for k in ("issued", "eligible"))
            if unmatched or not coverage or _rate(r, b, "coverage") not in (None, coverage):
                row.update(reason="missing or unmatched reports")
                return
    row.update(**_ci(x, samples()[1], median=True))
    if not n:
        row.update(reason="all differences tied")
        return
    start = max(wins, n-wins) if e4 else wins
    tail = sum(math.comb(n, k) for k in range(start, n+1))/2**n
    row.update(p_value=min(1., tail*(2 if e4 else 1)), reason=None)


def _adjust(rows, repetitions):
    adjusted = 0.
    for i, r in enumerate(sorted(rows, key=lambda r: 1. if r["p_value"] is None else r["p_value"])):
        r.update(verdict="inconclusive", resamples=repetitions, evidence="inconclusive")
        if r["p_value"] is None:
            continue
        adjusted = max(adjusted, min(1., (len(rows)-i)*r["p_value"]))
        r["p_adjusted"] = adjusted
        if repetitions != 10000:
            r.update(reason="diagnostic resample count")
            continue
        favorable = r["ci_high"] < 0 if r["favorable"] == "negative" else r["ci_low"] > 0
        reverse = r["ci_low"] > 0 if r["favorable"] == "negative" else r["ci_high"] < 0
        if adjusted < .05 and favorable:
            r.update(evidence="favorable", verdict="supported")
        elif reverse and (adjusted < .05 or r["test"].startswith("one-sided")):
            r.update(evidence="adverse", verdict="adverse")


def _screen(row, margin, selection=None):
    row["margin"] = margin
    row["breaches"] = list(selection["breaches"]) if selection else []
    if margin is False:
        row["breaches"].append("MAE above 105%")
    if row["evidence"] == "adverse":
        return
    if margin is None or (selection and not selection["complete"]):
        row.update(verdict="inconclusive", reason=row["reason"] or "incomplete screen support")
    elif row["breaches"]:
        row.update(verdict="failed_screen")


def _verdict(lead, tables, margins, checks):
    phase = [r for r in tables["significance"] if r["lead"] == lead]
    e4 = [r for r in tables["significance_e4"] if r["lead"] == lead]
    real, sim = margins
    gains = []
    for r in phase:
        if r["domain"] == "synthetic" and r["contrast"] in ("shap", *checks):
            _screen(r, sim["de"], checks.get(r["contrast"]))
            if r["verdict"] == "supported":
                gains.append(r["contrast"])
    for r in e4:
        if r["domain"] == "colombia":
            _screen(r, real[_focal("ph", "hybrid")])
        else:
            _screen(r, sim["hybrid"], checks["hybrid"])
    endpoints = {r["contrast"]: r["verdict"] for r in e4}
    passed = list(endpoints.values()).count("supported")
    decision = ("joint_support" if passed == 2 else "partial" if passed == 1 else
                "adverse" if "adverse" in endpoints.values() else
                "failed_screen" if "failed_screen" in endpoints.values() else "inconclusive")
    return dict(lead=lead, horizon="short" if lead < 6 else "medium" if lead == 6 else "long",
                phase4_supported=gains, e4=decision, endpoints=endpoints,
                adverse=[r["comparison"] for r in phase+e4 if r["verdict"] == "adverse"])


def _index(real, synthetic):
    panels = defaultdict(lambda: defaultdict(dict))
    blocks = defaultdict(dict)
    targets = {}
    for r in real:
        lead, i = r["lead"], r["origin"]
        if lead not in LEADS or i not in ORIGINS:
            raise ValueError("off-calendar real row")
        if any(not math.isfinite(r[k]) for k in ("forecast", "target", "mae")):
            raise ValueError("nonfinite real forecast")
        if r.get("crps") is not None and not math.isfinite(r["crps"]):
            raise ValueError("nonfinite CRPS")
        config = tuple(r[k] for k in ("arm", "mode", "path", "method"))
        group = panels[lead][config]
        if i in group:
            raise ValueError("duplicate forecast")
        if targets.setdefault((lead, i), r["target"]) != r["target"]:
            raise ValueError("unmatched forecast targets")
        group[i] = r
    for r in synthetic:
        lead, i = r["lead"], r["block"]
        if lead not in LEADS or i not in BLOCKS:
            raise ValueError("unknown synthetic block or lead")
        if i in blocks[lead]:
            raise ValueError("duplicate simulation block")
        if any(isinstance(v, float) and not math.isfinite(v) for v in r.values()):
            raise ValueError("nonfinite simulation endpoint")
        blocks[lead][i] = r
    return panels, blocks


def analyze(real, synthetic, *, dependence_ok=False, repetitions=10000):
    """Summarize flat forecasts and block aggregates. No implicit dependence approval."""
    if not isinstance(repetitions, int) or repetitions <= 0:
        raise ValueError("positive integer resample count required")
    panels, blocks = _index(real, synthetic)
    tables = {k: [] for k in ("metrics", "margins", "significance", "significance_e4",
                               "intervals", "selective", "verdicts")}
    support, cache = {}, {}
    def samples(real, e4):
        key = (real, e4)
        if key not in cache:
            cache[key] = _draws(real, (940001 if e4 else 930001)+int(not real), repetitions)
        return cache[key]

    for lead in LEADS:
        panel = panels[lead]
        sim = dict(sorted(blocks[lead].items()))
        margins = _real_metrics(panel, lead, tables), _sim_metrics(sim, lead, tables)
        checks = {}
        for policy in ("consensus", *PORTS, "hybrid"):
            checks[policy] = _selection(sim, lead, policy, lambda: samples(False, policy == "hybrid"))
            tables["selective"].append(checks[policy])
        support[lead] = margins, checks
        for arm in ("a", "b", "ols", *REFERENCES, "hybrid"):
            e4 = arm == "hybrid"
            row = _slot(lead, "crps" if e4 else f"ph-{arm}", True, e4, -1)
            _dm(panel, lead, arm, dependence_ok, row, lambda: samples(True, e4))
            tables["significance_e4" if e4 else "significance"].append(row)
        for name in ("ph-ols", "ph-persistence", "shap", "consensus", *PORTS, "risk"):
            e4 = name == "risk"
            row = _slot(lead, name, False, e4, -1 if e4 else 1)
            _sign(sim, row, lambda: samples(False, e4))
            tables["significance_e4" if e4 else "significance"].append(row)
    for family in ("significance", "significance_e4"):
        _adjust(tables[family], repetitions)
    tables["verdicts"] = [_verdict(h, tables, *support[h]) for h in LEADS]
    tables["pareto"] = list(_frontier(tables["metrics"]))
    tables["descriptive"] = list(_descriptive(tables["metrics"]))
    return tables
