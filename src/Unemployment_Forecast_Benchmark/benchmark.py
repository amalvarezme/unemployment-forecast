"""Summarize paired E1 records, separating delayed and primary calendars."""
from itertools import combinations
from collections import defaultdict

from Unemployment_Forecast import evaluation, attribution


ARMS = ("ph", "a", "b")


def reduce(windows, units, *, full=False):
    tables = {k: [] for k in ("forecasts", "failures", "sensitivity", "intervals")}
    streams = defaultdict(list)
    monthly, losses = [], []
    paired = 0
    for case in windows:
        label = {k: case[k] for k in ("track", "iso", "origin", "series", "cutoff")}
        if full:
            label["variant"] = case["variant"]
        runs = [r for r in units if r["case"] == label]
        references = evaluation.references(case) | case.get("classical", {})
        for job in runs:
            for arm, message in sorted(job["failures"].items()):
                tables["failures"].append(dict(**label, arm=arm, seed=job["seed"], error=message))
        complete = all(set(j["members"]) == set(ARMS) for j in runs) and bool(runs)
        if complete:
            paired += 1
        loss = {a: [] for a in ARMS}
        for j, lead in enumerate(case.get("horizons",case["leads"])):
            y = case["targets"][j]
            row = dict(**label, lead=lead, target_date=case["dates"][j], target=y,
                       scale=case["scale"], paired=complete)
            if full:
                row["nonoverlap_subset"] = case["nonoverlap_subset"]
            for arm, estimates in sorted(references.items()) if full else references.items():
                err = abs(estimates[j]-y)
                tables["forecasts"].append(dict(**row, arm=arm, forecast=estimates[j],
                    mae=err, mase=err/case["scale"] if case["scale"] else None, crps=None))
            for arm in ARMS:
                if not runs or any(arm not in r["members"] for r in runs):
                    continue
                members = [r["members"][arm] for r in runs]
                means = [m["means"][j] for m in members]
                metrics = evaluation.score(y, means, [m["sigma"] for m in members], case["scale"])
                record = dict(**row, **metrics, arm=arm, member_min=min(means), member_max=max(means))
                tables["forecasts"].append(record)
                streams[case["track"], case["iso"], arm, lead, case.get("variant","price_check")].append(record)
                loss[arm].append(metrics["mase"])
                for driver in ("cpi", "fx"):
                    effects = [[m["attribution"][ref][driver][j] for m in members]
                               for ref in ("mean", "median")]
                    tables["sensitivity"].append(dict(**label, lead=lead, arm=arm, driver=driver,
                        reference=attribution.agreement(zip(*effects)),
                        members_mean=attribution.agreement(combinations(effects[0], 2)),
                        members_median=attribution.agreement(combinations(effects[1], 2))))
        if case["track"] == "COL-M" and case.get("variant","price_check") == "price_check":
            monthly.append(case["origin"])
            losses.append([loss[a] if len(loss[a]) == 3 else [None]*3 for a in ARMS])
    for (track, iso, arm, lead, variant), rows in streams.items():
        inputs = [[r[k] for r in rows] for k in ("origin", "target", "forecast", "spread")]
        for level in (.8, .95):
            # The forecast is scored at origin+h but its inputs stop at origin-delay.
            delay = {"price_check":0, "lag1":1, "lag2":2}[variant]
            for record in evaluation.intervals(*inputs, lead+delay, level):
                if full:
                    record["variant"] = variant
                tables["intervals"].append(dict(track=track, iso=iso, arm=arm, lead=lead,
                                                coverage=level, **record))
    summary = dict(scale="pilot", h1="inconclusive", paired_origins=paired, origins=len(windows),
                   successful_fits=sum(len(r["members"]) for r in units),
                   failed_fits=len(tables["failures"]),
                   inference=evaluation.block_tests(monthly, losses),
                   references=["persistence", "seasonal", "arx"],
                   not_run=["ETS", "auto-ARIMA", "NHITS (optional)"])
    if full:
        summary.update(scale="v01-e1", references=sorted(references),
                       inference=primary_inference(tables["forecasts"]),
                       not_run=["NHITS (optional)", "six-Q lag2: only seven common dates"])
        tables["aggregates"] = aggregates(tables["forecasts"])
    return summary, tables


def aggregates(rows):
    """Average matched origins within lead, then equal-weight leads and countries."""
    from statistics import fmean

    def key(row):
        return tuple(row[col] for col in ("track", "iso", "origin", "lead", "arm"))

    def metrics(group):
        return {m: fmean(r[m] for r in group) if all(r[m] is not None for r in group) else None
                for m in ("mae", "mase", "crps")}

    support = defaultdict(set)
    for row in rows:
        if row["paired"]:
            support[row["variant"]].add(key(row))
    groups = defaultdict(list)
    for row in rows:
        if not row["paired"]:
            continue
        variant = row["variant"]
        subsets = ["all", "before_2020" if row["target_date"] < "2020" else "since_2020"]
        if row["nonoverlap_subset"]:
            subsets.append("nonoverlap")
        for lag in ("lag1","lag2"):
            if (variant in ("price_check",lag) and key(row) in support[lag]
                    and key(row) in support["price_check"]):
                subsets.append("paired_"+lag)
        for subset in subsets:
            groups[variant,row["track"],row["arm"],subset,row["iso"],row["lead"]].append(row)
    country = defaultdict(list)
    for (v,t,a,s,i,h), records in sorted(groups.items()):
        country[v,t,a,s,i].append(dict(variant=v,track=t,arm=a,subset=s,iso=i,lead=h,
                                           n=len(records), **metrics(records)))
    output, macro = [], defaultdict(list)
    for (v,t,a,s,i), records in country.items():
        records.append(dict(variant=v,track=t,arm=a,subset=s,iso=i,lead="all",
                            n=sum(r["n"] for r in records), **metrics(records)))
        for row in records:
            macro[v,t,a,s,row["lead"]].append(row)
            output.append(row)
    for (v,t,a,s,h), records in macro.items():
        output.append(dict(variant=v,track=t,arm=a,subset=s,iso="macro",lead=h,
                           countries=len(records),n=sum(r["n"] for r in records), **metrics(records)))
    return output


def primary_inference(rows, *, dependence_ok=False):
    """Only the complete primary calendar is eligible for a confirmatory decision."""
    origins = [f"{2014+i//12}-{1+i%12:02}" for i in range(84)]
    expected = {(o, a, h) for o in origins for a in ARMS for h in (6,9,12)}
    losses = {}
    missing = dict(status="not_estimable", h1="inconclusive", reason="incomplete primary support")
    for row in rows:
        if (row["variant"] != "price_check" or row["track"] != "COL-M"
                or row["iso"] != "COL" or row["arm"] not in ARMS):
            continue
        key = (row["origin"], row["arm"], row["lead"])
        if key in losses or not row["paired"] or row["mase"] is None:
            return missing
        losses[key] = row["mase"]
    if set(losses) != expected:
        return missing
    panel = [[[losses[o,a,h] for h in (6,9,12)] for a in ARMS] for o in origins]
    result = evaluation.block_tests(origins, panel, dependence_ok=dependence_ok)
    result["h1"] = "inconclusive"
    if result["status"] == "estimated":
        favorable = sum(c["effect_size"] < 0 and c["p_adjusted"] < .05 for c in result["contrasts"])
        if favorable == 2 and result["mcs"] == ["ph"]:
            result["h1"] = "supported"
        elif "ph" not in result["mcs"] and any(
                c["effect_size"] > 0 and c["comparison"].split("-")[-1] in result["mcs"]
                for c in result["contrasts"]):
            result["h1"] = "contradicted"
        elif favorable == 1:
            result["h1"] = "partial"
    return result
