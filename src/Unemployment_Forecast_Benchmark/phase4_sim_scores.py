"""Block-local reporting policies. No decisions use test outcomes or oracle signs."""

import math

import numpy as np

from Unemployment_Forecast import selection, uncertainty as uq

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v03.md",
    "sections": ["E2", "E3", "E4"],
    "experiments": ["E2", "E3", "E4"],
    "invariants": ["mass_order_and_common_eligibility", "frozen_split_and_matched_counts"],
}

LEADS = (1, 3, 6, 9, 12)
LEVELS = (.8, .95)


def _views(plain, mc):
    yield "de", plain, slice(None), slice(None)
    if mc is not None:
        yield "single", plain, slice(1), slice(None)
        yield "mc", mc, slice(1), slice(None)
        yield "hybrid", mc, slice(None), slice(None)
        if mc["prediction"].shape[1] >= 6:
            yield "mc6", mc, slice(1), slice(6)
            yield "hybrid6", mc, slice(None), slice(1)


def summarize(plain, mc, calibration):
    """Collapse member × mask axes only after computing empirical statistics."""
    methods = {}
    for name, data, members, draws in _views(plain, mc):
        y = data["prediction"][members, draws]
        a = data["output"][members, draws]
        summary = uq.attribution_summary(a)
        row = dict(mean=y.mean((0, 1)), spread=y.std((0, 1)), width=summary["width"])
        if not calibration:
            b = data["bounds"][members, draws]
            hull = np.stack((b[..., 0].min((0, 1)), b[..., 1].max((0, 1))), -1)
            internal = data["internal"][members, draws]
            row.update(attribution=summary, fine=selection.signs(hull), hull=hull,
                       paths=len(y)*y.shape[1], member_var=y.mean(1).var(0),
                       mask_var=y.var(1).mean(0),
                       internal=internal.reshape(-1, *internal.shape[2:]),
                       raw=np.quantile(y, [.10, .90, .025, .975], axis=(0, 1)))
        methods[name] = row
    return methods


def calibrate(systems):
    """One radius per method × lead × level. None denotes the whole real line."""
    y = np.concatenate([s["y"] for s in systems])
    n = len(y)
    frozen = {}
    for name in systems[0]["methods"]:
        samples = [s["methods"][name] for s in systems]
        errors = np.sort(abs(np.concatenate([s["mean"] for s in samples])-y), axis=0)
        radii = {}
        for level in LEVELS:
            k = math.ceil((n+1)*level)
            radii[str(level)] = errors[k-1].tolist() if k <= n else None
        frozen[name] = dict(n=n, radii=radii, **{
            k: np.median(np.concatenate([s[k] for s in samples]), axis=0).tolist()
            for k in ("spread", "width")})
    return frozen


def propose(values, eligible):
    """[paths, origins] within one port, lead and test system; no labels."""
    pos = (values > selection.EPS).sum(0)
    neg = (values < -selection.EPS).sum(0)
    mass = np.maximum(pos, neg)
    mean = abs(values.mean(0))
    idx = np.flatnonzero(eligible & (10*mass >= 9*len(values)))
    return [(int(i), 1 if pos[i] > neg[i] else -1)
            for i in sorted(idx, key=lambda i: (-mass[i], -mean[i], i))]


def score(proposals, eligible, truth):
    signs = np.zeros_like(eligible, dtype=int)
    for i, sign in proposals:
        signs[i] = sign
    return selection.tally(eligible, signs, truth)


def _decisions(cells, methods, choices, port, sl):
    eligible = cells["fine"][sl] == 0
    x = cells["values"][(slice(None), *sl)]
    rules = dict(consensus=(6, 6, selection.EPS), pooled=choices["pooled"]["rule"],
                 separate=choices[port]["rule"])
    decisions = {}
    for policy, rule in rules.items():
        vote = selection.vote(x, rule)*eligible
        magnitude, kept = selection.match(x.mean(0), eligible, np.count_nonzero(vote))
        decisions[policy] = (vote, magnitude, kept)
    proposed = {name: propose(m["internal"][(slice(None), *sl)], eligible)
                for name, m in methods.items()}
    return eligible, decisions, proposed


def _reports(result, cells, methods, system):
    choices = result["frozen"]["choices"]
    output = {}
    for port, i in selection.PORT_INDEX:
        for j, lead in enumerate(LEADS):
            sl = (slice(None), i, j)
            eligible, decisions, proposed = _decisions(cells, methods, choices, port, sl)
            truth = cells["truth"][sl]
            tags = dict(system=system, port=port, lead=lead)
            reports = {}
            for policy, (vote, magnitude, kept) in decisions.items():
                rule = selection.tally(eligible, vote, truth)
                matched = selection.tally(eligible, magnitude, truth, kept)
                result["counts"].append(dict(tags, policy=policy, comparator="magnitude",
                                             rule=rule, matched=matched))
                reports[policy] = rule
                if policy == "consensus":
                    reports["magnitude"] = matched
            for name, candidates in proposed.items():
                reports["all_"+name] = score(candidates, eligible, truth)
                if name == "de":
                    continue
                k = min(len(candidates), len(proposed["de"]))
                rule = score(candidates[:k], eligible, truth)
                matched = score(proposed["de"][:k], eligible, truth)
                result["counts"].append(dict(tags, policy=name, comparator="de", rule=rule,
                    matched=matched, unmatched=reports["all_"+name], de_unmatched=reports["all_de"]))
                reports[name] = rule
                reports["de" if name == "hybrid" else "de_vs_"+name] = matched
            output[port, lead] = reports
    return output


def _bands(method, frozen):
    for k, level in enumerate(LEVELS):
        low, high = method["raw"][2*k:2*k+2]
        yield "raw", level, low, high
        radius = frozen["radii"][str(level)]
        if radius is None:
            yield "split", level, None, None
        else:
            yield "split", level, method["mean"]-radius, method["mean"]+radius


def _intervals(result, name, method, frozen, y, system):
    example = {}
    for kind, level, low, high in _bands(method, frozen):
        finite = low is not None
        if system == 0:
            example[f"{kind}_{level}"] = [low[0].tolist(), high[0].tolist()] if finite else None
        if finite:
            scores = uq.interval_score(y, low, high, level)
            covered = (low <= y) & (y <= high)
        for j, lead in enumerate(LEADS):
            n = len(y)
            coverage = float(covered[:, j].mean()) if finite else 1.
            result["intervals"].append(dict(system=system, method=name, lead=lead, kind=kind,
                level=level, count=n, finite=n if finite else 0, unbounded=0 if finite else n,
                unsupported=0, empty=0, coverage=coverage, finite_coverage=coverage if finite else None,
                unbounded_rate=0. if finite else 1., empty_rate=0., unsupported_rate=0.,
                width=float((high[:, j]-low[:, j]).mean()) if finite else None,
                score=float(scores[:, j].mean()) if finite else None))
    return example


def _cells(result, name, method, frozen, ref, y, system):
    attr = method["attribution"]
    high_y = method["spread"] > frozen["spread"]
    high_a = method["width"] > frozen["width"]
    instability = 1.-np.maximum.reduce([attr[k] for k in ("positive", "negative", "zero")])
    err = abs(method["mean"]-y)
    shap_err = abs(attr["mean"]-ref["phi"][..., 0])
    internal_err = abs(method["internal"].mean(0)-(ref["phi"][..., 1]+ref["phi"][..., 2]))
    for port, i in selection.PORT_INDEX:
        for j, lead in enumerate(LEADS):
            sl = (slice(None), i, j)
            tags = dict(method=name, system=system, port=port, lead=lead)
            summary = {k: np.asarray(a[..., i, j]).mean(-1).tolist() for k, a in attr.items()}
            result["diagnostics"].append(dict(tags, n=len(y), attribution=summary,
                shap_mae=float(shap_err[sl].mean()),
                internal_mae=float(internal_err[sl].mean()),
                fine_releases=int(np.count_nonzero(method["fine"][sl])),
                forecast_member_var=float(method["member_var"][:, j].mean()),
                forecast_mask_var=float(method["mask_var"][:, j].mean()),
                degenerate_forecast=int((method["spread"][:, j] == 0).sum()),
                degenerate_explanation=int((method["width"][sl] == 0).sum())))
            for fy in (False, True):
                for fa in (False, True):
                    mask = (high_y[:, j] == fy) & (high_a[sl] == fa)
                    n = int(mask.sum())
                    result["cells"].append(dict(tags, high_forecast=fy, high_explanation=fa, n=n,
                        degenerate_forecast=int((method["spread"][mask, j] == 0).sum()),
                        degenerate_explanation=int((method["width"][sl][mask] == 0).sum()),
                        mae=float(err[mask, j].mean()) if n else None,
                        shap_mae=float(shap_err[sl][mask].mean()) if n else None,
                        instability=float(instability[sl][mask].mean()) if n else None))


def _errors(mean, output, truth, y):
    return dict(error=mean-y, shap_error=abs(output-truth))


def diagnose(result, cells, methods, ref, system, ols, persistence, plain, mc):
    """Return only compact within-system data for block reduction."""
    reports = _reports(result, cells, methods, system)
    y, truth = cells["y"], ref["phi"][..., 0]
    errors = dict(ols=_errors(*ols, truth, y),
                  persistence=_errors(persistence, np.zeros_like(truth), truth, y))
    for name, method in methods.items():
        frozen = result["frozen"]["calibration"][name]
        attr = method["attribution"]
        errors[name] = dict(_errors(method["mean"], attr["mean"], truth, y), paths=method["paths"])
        bands = _intervals(result, name, method, frozen, y, system)
        _cells(result, name, method, frozen, ref, y, system)
        if system == 0:
            result["example"]["estimators"][name] = dict(forecast=method["mean"][0].tolist(),
                bands=bands, hull=method["hull"][0].tolist(), fine=method["fine"][0].tolist(),
                attribution={key: a[..., 0, :, :].tolist() for key, a in attr.items()})
    if system == 0:
        result["example"].update(persistence=persistence[0].tolist(), ols=ols[0][0].tolist())
    for regime, data in (("plain", plain), ("dropout", mc)):
        if data is None:
            continue
        for i, seed in enumerate(result["seeds"]["members"]):
            errors_y = data["prediction"][i].mean(0)-y
            errors_a = data["output"][i].mean(0)-truth
            result["seed_diagnostics"].append(dict(system=system, regime=regime, seed=seed,
                mae=abs(errors_y).mean(0).tolist(), shap_mae=abs(errors_a[:, :3]).mean((0, 1)).tolist()))
    return dict(reports=reports, errors=errors)


def _pool(systems, lead, ports):
    groups = [s["reports"][p, lead] for s in systems for p in ports]
    return {name: selection.combine([g[name] for g in groups]) for name in groups[0]}


def rows(result, systems):
    table = []
    timing = result["timing"]
    for j, lead in enumerate(LEADS):
        pooled = _pool(systems, lead, selection.PORTS[:3])
        row = dict(block=result["block"], lead=lead, methods={}, ports={}, policies=pooled,
                   numerical_ok=True, stability_ok="hybrid" in pooled)
        for port in selection.PORTS:
            by_port = _pool(systems, lead, [port])
            result["ports"].append(dict(port=port, lead=lead, policies=by_port))
            if port != "null":
                row["ports"][port] = by_port["separate"]
                a, b = (by_port[k]["recovery"] for k in ("separate", "consensus"))
                row[port+"_gain"] = None if None in (a, b) else a-b
        for policy in ("consensus", "magnitude", "de", "hybrid"):
            for metric in ("risk", "coverage", "recovery"):
                row[policy+"_"+metric] = pooled.get(policy, {}).get(metric)
        for name, data in systems[0]["errors"].items():
            error = np.concatenate([s["errors"][name]["error"][:, j] for s in systems])
            shap = np.concatenate([s["errors"][name]["shap_error"][:, :3, j] for s in systems])
            null = np.concatenate([s["errors"][name]["shap_error"][:, 3, j] for s in systems])
            metrics = dict(mae=float(abs(error).mean()), rmse=float(np.sqrt((error**2).mean())),
                           shap_mae=float(shap.mean()), null_shap_mae=float(null.mean()))
            if name in ("ols", "persistence"):
                fit = result["ols_fit_seconds"] if name == "ols" else 0.
                metrics["cost_seconds"] = (timing[name]-fit)/(len(error)*len(LEADS))
            else:
                tag = "plain" if name in ("single", "de") else "mc"
                paths = systems[0]["errors"]["de" if tag == "plain" else "hybrid"]["paths"]
                # Timed inference spans calibration and test, each covering the same number of cases.
                n = 2*len(error)*len(LEADS)
                cost = timing["inference_"+tag]*data["paths"]/(paths*n)
                metrics.update(cost_seconds=cost, paths=data["paths"],
                               coverage=pooled["all_"+name]["coverage"])
                row["methods"][name] = metrics
            if name in ("ols", "persistence", "de", "hybrid"):
                prefix = "ph" if name == "de" else name
                row.update({prefix+"_"+k: v for k, v in metrics.items()})
        row.setdefault("hybrid_mae", None)
        table.append(row)
    return table
