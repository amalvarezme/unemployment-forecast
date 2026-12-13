"""Reduce the fixed local rehearsal, never a confirmatory comparison."""
from itertools import combinations
from collections import defaultdict

from Unemployment_Forecast import evaluation, attribution


ARMS = ("ph", "a", "b")


def reduce(windows, units):
    tables = {k: [] for k in ("forecasts", "failures", "sensitivity", "intervals")}
    streams = defaultdict(list)
    monthly, losses = [], []
    paired = 0
    for case in windows:
        label = {k: case[k] for k in ("track", "iso", "origin", "series", "cutoff")}
        runs = [r for r in units if r["case"] == label]
        references = evaluation.references(case)
        for job in runs:
            for arm, message in sorted(job["failures"].items()):
                tables["failures"].append(dict(**label, arm=arm, seed=job["seed"], error=message))
        complete = all(set(j["members"]) == set(ARMS) for j in runs) and bool(runs)
        if complete:
            paired += 1
        loss = {a: [] for a in ARMS}
        for j, lead in enumerate(case["leads"]):
            y = case["targets"][j]
            row = dict(**label, lead=lead, target_date=case["dates"][j], target=y,
                       scale=case["scale"], paired=complete)
            for arm, estimates in references.items():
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
                streams[case["track"], case["iso"], arm, lead].append(record)
                loss[arm].append(metrics["mase"])
                for driver in ("cpi", "fx"):
                    effects = [[m["attribution"][ref][driver][j] for m in members]
                               for ref in ("mean", "median")]
                    tables["sensitivity"].append(dict(**label, lead=lead, arm=arm, driver=driver,
                        reference=attribution.agreement(zip(*effects)),
                        members_mean=attribution.agreement(combinations(effects[0], 2)),
                        members_median=attribution.agreement(combinations(effects[1], 2))))
        if case["track"] == "COL-M":
            monthly.append(case["origin"])
            losses.append([loss[a] if len(loss[a]) == 3 else [None]*3 for a in ARMS])
    for (track, iso, arm, lead), rows in streams.items():
        inputs = [[r[k] for r in rows] for k in ("origin", "target", "forecast", "spread")]
        for level in (.8, .95):
            for record in evaluation.intervals(*inputs, lead, level):
                tables["intervals"].append(dict(track=track, iso=iso, arm=arm, lead=lead,
                                                coverage=level, **record))
    summary = dict(scale="pilot", h1="inconclusive", paired_origins=paired, origins=len(windows),
                   successful_fits=sum(len(r["members"]) for r in units),
                   failed_fits=len(tables["failures"]),
                   inference=evaluation.block_tests(monthly, losses),
                   references=["persistence", "seasonal", "arx"],
                   not_run=["ETS", "auto-ARIMA", "NHITS (optional)"])
    return summary, tables
