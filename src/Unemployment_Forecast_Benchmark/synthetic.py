"""Instrument v01 E2 and replay E3 without fitting or selecting on test outcomes."""

from fractions import Fraction
import time
import numpy as np
import torch

from Unemployment_Forecast import attribution, evaluation, selection, simulation

PORTS = selection.PORTS
GROUPS = selection.GROUPS
HORIZONS = simulation.HORIZONS


def design(rehearsal, representative):
    if representative and not rehearsal:
        raise ValueError("representative timing requires rehearsal")
    small = rehearsal and not representative
    return dict(scope="rehearsal" if rehearsal else "v01", blocks=1 if rehearsal else 20,
                members=6, steps=1 if small else 300, train=64 if small else 2048,
                validation=8 if small else 64, systems=2 if small else 12, origins=4 if small else 64)


def _hull(bounds):
    return np.stack((bounds[..., 0].min(0), bounds[..., 1].max(0)), axis=-1)


def _fine_diagnostics(bounds, decisions):
    stable = selection.signs(bounds)
    ambiguous = (bounds[..., 0] < -.01) & (bounds[..., 1] > .01)
    issued = decisions != 0
    return dict(stable=int(np.count_nonzero(stable)), ambiguous=int(ambiguous.sum()),
                ambiguous_detected=int((ambiguous & ~issued).sum()),
                ambiguous_released=int((ambiguous & issued).sum()),
                unresolved=int(((stable == 0) & ~ambiguous).sum()),
                unresolved_released=int(((stable == 0) & ~ambiguous & issued).sum()),
                wrong_stable=int((stable*decisions < 0).sum()),
                correct_stable=int((stable*decisions > 0).sum()))


def system(arm, models, seeds, n, defects, *, calibration=False, illustrate=False):
    """Estimates are in physical input order. Oracle values never enter the hull."""
    plant = simulation.Plant(arm, seeds[0])
    (history, w, y), origin, order = simulation.generate(plant, seeds[1], n)
    games = [attribution.game(net, history, w, order, defects, illustrate=illustrate) for net in models]
    fitted = np.stack([g["phi"] for g in games])
    hull = _hull(np.stack([g["bounds"] for g in games]))
    fine = selection.signs(hull)
    internal = fitted[..., 1] + fitted[..., 2]
    attribution.check(defects, "internal_shapley", internal, fitted[..., 0]-fitted[..., 3])
    ref = attribution.reference(plant, origin, w, order, defects)
    teacher = attribution.game(plant, origin, w, order, defects, illustrate=illustrate)
    for key in ("phi", "bounds", "states"):
        attribution.check(defects, "oracle_"+key, ref[key], teacher[key])
    truth_y = y[:, [0, 5, 11]].numpy()
    attribution.check(defects, "oracle_forecast", truth_y, teacher["prediction"])
    truth = ref["phi"][..., 1] + ref["phi"][..., 2]
    data = dict(values=internal, truth=truth, fine=fine)
    if calibration:
        return data
    predictions = np.stack([g["prediction"] for g in games])
    means = fitted.mean(0)
    errors = abs(means-ref["phi"]).mean(0)
    power = np.stack([g["power"] for g in games]).mean(0).mean(0)
    deletion = np.stack([g["deletion"] for g in games]).mean(0).mean(0)
    diagnostics = {}
    for i, port in enumerate(PORTS):
        for j, h in enumerate(HORIZONS):
            sl = (slice(None), i, j)
            main, shear = ref["bounds"][sl], ref["shear"][sl]
            diagnostics[f"{port}_h{h}"] = dict(
                mae=dict(zip(("output", "interaction", "signed_resistance", "forcing"), errors[i, j].tolist())),
                internal_mae=float(abs(internal.mean(0)[sl]-truth[sl]).mean()),
                absolute_power=float(power[i, j]), deletion_change=float(deletion[i, j]),
                fine_issued=int(np.count_nonzero(fine[sl])), cells=n,
                U=_fine_diagnostics(main, fine[sl]), X=_fine_diagnostics(shear, fine[sl]),
                expanded=_fine_diagnostics(_hull(np.stack([main, shear])), fine[sl]))
    data.update(seeds=seeds, diagnostics=diagnostics, output_shapley=means[..., 0].tolist(),
                rmse=float(np.sqrt(np.mean((predictions.mean(0)-truth_y)**2))))
    if illustrate:
        data["illustration"] = dict(history=history[0].tolist(), future=w[0].tolist(),
            paths=[g["paths"] for g in games], oracle_paths=teacher["paths"],
            truth=truth_y[0].tolist(), forecasts=predictions[:, 0].tolist(),
            components=fitted[:, 0].tolist(), oracle=ref["phi"][0].tolist(),
            intervals=ref["bounds"][0].tolist(), shear=ref["shear"][0].tolist(),
            learned_hull=hull[0].tolist(), fine=fine[0].tolist(),
            residuals=dict(defects), horizons=list(HORIZONS), ports=list(PORTS))
    return data


def _example(rows, mask, system_id, decisions, matched):
    found = np.argwhere(mask[:, :3])
    if not found.size:
        return None
    o, p, h = map(int, found[0])
    return dict(system=system_id, origin=o, port=PORTS[p], horizon=HORIZONS[h],
                estimates=rows["values"][:, o, p, h].tolist(), truth=float(rows["truth"][o, p, h]),
                sign=int(decisions[o, p, h]), magnitude=int(matched[o, p, h]))


def measure(arm, b, config, freeze):
    """One training block. A durable freeze is required before generating test paths."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.perf_counter()
    seeds = simulation.seeds(arm, b, config["scope"] == "rehearsal")
    for tag in ("calibration", "test"):
        seeds[tag] = seeds[tag][:config["systems"]]
    records, systems, defects = [], [], {}
    result = dict(arm=arm, block=b, seeds=seeds, fits=records, defects=defects, systems=systems,
                  first_eligible=None, first_withheld=None, failure=None)
    stage = "source"
    try:
        plant = simulation.Plant(arm)
        train = simulation.generate(plant, seeds["training"], config["train"])[0]
        val = simulation.generate(plant, seeds["validation"], config["validation"])[0]
        members = []
        for seed in seeds["members"]:
            stage = f"fit {seed}"
            net, record = simulation.fit(arm, seed, train, val, config["steps"])
            records.append(record)
            members.append((record["rmse"], seed, net))
        ranked = sorted(members, key=lambda row: row[:2])
        models = [r[2] for r in ranked]
        stage = "calibration"
        calibration = [system(arm, models, pair, config["origins"], defects, calibration=True)
                       for pair in seeds["calibration"]]
        choices = selection.calibrate(calibration) if arm == "main" else {}
        locked = dict(arm=arm, block=b, ranked_seeds=[r[1] for r in ranked],
                      validation_rmse=[r[0] for r in ranked], calibration=seeds["calibration"],
                      choices=choices)
        result["frozen"] = freeze(locked)
        for i, pair in enumerate(seeds["test"]):
            stage = f"test {i}"
            illustrate = i == 0 and b in (0, config["blocks"]-1)
            rows = system(arm, models, pair, config["origins"], defects, illustrate=illustrate)
            counts, decisions, magnitude = selection.report(rows, choices, "unanimous")
            eligible = rows["fine"] == 0
            for key, mask in [("first_eligible", eligible), ("first_withheld", eligible & (decisions == 0))]:
                if result[key] is None:
                    result[key] = _example(rows, mask, i, decisions, magnitude)
            if illustrate:
                rows["illustration"].update(unanimous=decisions[0].tolist(), magnitude=magnitude[0].tolist())
            rows["counts"] = counts
            for key in ("values", "truth", "fine"):
                rows[key] = rows[key].tolist()
            systems.append(rows)
        result["counts"] = selection.aggregate([s["counts"] for s in systems])
    except (ArithmeticError, RuntimeError) as exc:
        result["failure"] = dict(stage=stage, reason=str(exc))
    result["seconds"] = time.perf_counter()-start
    return result


def _risk_effect(counts):
    a, b = counts["rule"]["risk"], counts["magnitude"]["risk"]
    return None if a is None or b is None else b-a


def e2_tables(blocks):
    tables = dict(counts=[], diagnostics=[], failures=[], losses=[], effects=[], systems=[])
    for block in blocks:
        meta = dict(block=block["block"], arm=block["arm"])
        if block["failure"]:
            tables["failures"].append(dict(meta, **block["failure"]))
        else:
            tables["effects"].append(dict(meta, effect=_risk_effect(block["counts"]["all"]),
                                          **block["counts"]["all"]))
            for group, counts in block["counts"].items():
                tables["counts"].append(dict(meta, group=group, **counts))
        for i, system_ in enumerate(block["systems"]):
            for group, row in system_["diagnostics"].items():
                tables["diagnostics"].append(dict(meta, system=i, group=group, **row))
            for group, row in selection.aggregate([system_["counts"]]).items():
                tables["systems"].append(dict(meta, system=i, group=group, **row))
        if block["fits"]:
            losses = np.array([fit["mse"] for fit in block["fits"]])
            for i, (mean, sd) in enumerate(zip(losses.mean(0), losses.std(0))):
                tables["losses"].append(dict(meta, step=i+1, mean=float(mean), sd=float(sd)))
    return tables


def _metrics(rows):
    metrics = {k: evaluation.block_interval([r[k] for r in rows]) for k in ("coverage", "risk", "recovery")}
    # Keep integer counts through the decision. Rounded means are for display only.
    if len(rows) == 20:
        for key, denominator in (("coverage", "eligible"), ("recovery", "eligible"), ("risk", "issued")):
            if any(not r[denominator] for r in rows):
                continue
            def numerator(r):
                if key == "coverage":
                    return r["issued"]
                if key == "recovery":
                    return r["correct"]
                return r["issued"] - r["correct"]
            mean = sum(Fraction(numerator(r), r[denominator]) for r in rows)/len(rows)
            metrics[key].update(estimate=float(mean), exact=str(mean))
    return metrics


def _verdict(row, metrics):
    if any(m["estimate"] is None for m in metrics.values()):
        return "inconclusive"
    amounts = {k: Fraction(m.get("exact", str(m["estimate"]))) for k, m in metrics.items()}
    if row["comparison"] != "H2" and amounts["risk"] > Fraction(1, 10):
        return "contradicted"
    if row["p_adjusted"] is None:
        return "inconclusive"
    positive = row["effect_size"] > 0 and row["p_adjusted"] < .05 and row["ci_low"] > 0
    if row["comparison"] == "H2":
        if positive:
            return "supported" if amounts["recovery"] >= Fraction(1, 2) else "partial"
        return "not_supported" if row["ci_high"] < 0 else "inconclusive"
    if positive and min(amounts["coverage"], amounts["recovery"]) >= Fraction(1, 10):
        return "supported"
    return "inconclusive"


def replay(blocks, freezes):
    """E3 consumes frozen primary artifacts. No refit, model ranking or grid search."""
    tables = dict(blocks=[], systems=[], breaches=[], metrics=[], illustrations=[])
    effects = {name: [] for name in ("H2", *GROUPS)}
    by_group = {k: [] for k in effects}
    for block, frozen in zip(blocks, freezes, strict=True):
        b = block["block"]
        if block["failure"]:
            for key in effects:
                effects[key].append(None)
            continue
        choices = frozen["choices"]
        counts = {}
        for policy in selection.POLICIES:
            systems = []
            for i, system_ in enumerate(block["systems"]):
                rows, decisions, mag = selection.report(system_, choices, policy)
                if policy == "unanimous" and rows != system_["counts"]:
                    raise ValueError("E2 and E3 disagree on paired cells")
                systems.append(rows)
                if "illustration" in system_:
                    truth = np.asarray(system_["truth"][0])
                    reference = np.where(abs(truth) > selection.EPS, np.sign(truth), 0)
                    tables["illustrations"].append(dict(block=b, policy=policy, signs=decisions[0].tolist(),
                        matched=mag[0].tolist(), reference=reference.astype(int).tolist(),
                        example=system_["illustration"]))
                for key, data in selection.aggregate([rows]).items():
                    tables["systems"].append(dict(block=b, system=i, policy=policy, group=key, **data))
            counts[policy] = selection.aggregate(systems)
            for key, data in counts[policy].items():
                tables["blocks"].append(dict(block=b, policy=policy, group=key, **data))
        primary = counts["unanimous"]["all"]
        effects["H2"].append(_risk_effect(primary))
        by_group["H2"].append(primary["rule"])
        for key in GROUPS:
            rule = counts["separate"][key]["rule"]
            base = counts["unanimous"][key]["rule"]
            effects[key].append(rule["recovery"]-base["recovery"] if rule["eligible"] else None)
            by_group[key].append(rule)
    for row in tables["systems"] + tables["blocks"]:
        if row["rule"]["risk"] is not None and row["rule"]["risk"] > .10:
            tables["breaches"].append(row)
    for policy in selection.POLICIES:
        for group in (*GROUPS, "all", *PORTS, *(f"null_h{h}" for h in HORIZONS)):
            rows = [r for r in tables["blocks"] if r["policy"] == policy and r["group"] == group]
            tables["metrics"].append(dict(group=group, policy=policy, **{
                k: _metrics([r[k] for r in rows]) for k in ("rule", "magnitude")}))
    significance = evaluation.sign_family(effects)
    for row in significance:
        metrics = _metrics(by_group[row["comparison"]])
        row["verdict"] = _verdict(row, metrics) if metrics["risk"]["estimate"] is not None else "inconclusive"
        row["metrics"] = metrics
    passed = sum(r["verdict"] == "supported" for r in significance[1:])
    worst = max((r for r in significance[1:] if r["metrics"]["risk"]["estimate"] is not None),
                key=lambda r: r["metrics"]["risk"]["estimate"], default=None)
    verdict = "supported" if passed == 9 else "partial" if passed else "inconclusive"
    if not passed and any(r["verdict"] == "contradicted" for r in significance[1:]):
        verdict = "contradicted"
    return dict(fits=0, verdict=verdict, H2=significance[0]["verdict"], passed_groups=passed,
                worst_group=worst["comparison"] if worst else None), tables, significance
