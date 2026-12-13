"""Isolated pilot and locked E1/E2/E3 schedules. Default command remains pilot-only."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import tempfile
import time

import numpy as np
import torch

from Unemployment_Forecast import data, dynamics, forecast, simulation
from . import benchmark, classical, synthetic

REPO = Path(__file__).resolve().parents[2]
DOCUMENTS = {
    "experiments/experiments-retrospective-unemployment-forecasting-and-selective-shapley-v01.md":
        "fe9e8b955e78ebb83e6489654737e0378bb4a1fa51fed6e75735266aa021b077",
    "proposals/research-concept-hamiltonian-informed-neural-forecasting-of-unemployment-r08.md":
        "68a4743bf204cf96f37393dbfca7c862986fc54f0fe1109071ef392abbaa620c",
}
PRODUCT = REPO/"Unemployment-Forecast"
PANEL = next((p/"datasets/panel-r08" for p in REPO.parents if (p/"datasets/panel-r08/temporal/enrollment/manifest.json").is_file()), REPO.parents[1]/"datasets/panel-r08")
OUTPUT = PRODUCT/"Results/e1"
LOCK = "bc3a2436f15d09d76417fce5c10586a877f7f503389d0e43396331ab6884931c"
# Boundary dates exercise expanding history, not a sample for inference.
CASES = {"COL-M": ("2014-01", "2020-12"), "four-Q": ("2016-Q4", "2020-Q4"),
         "six-Q": ("2016-Q4", "2018-Q4")}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_panel(root):
    root = Path(root)
    folder = root/"temporal/enrollment"
    path = folder/"manifest.json"
    if not path.is_file() or sha(path) != LOCK:
        raise ValueError("missing or changed enrollment manifest")
    manifest = json.loads(path.read_text())
    if (manifest["blocked_tracks"] or manifest["status_counts"]["fail"]
            or manifest["outputs"]["keys.csv"]["rows"] != 618):
        raise ValueError("enrollment blocked")
    for file, digest in manifest["inputs"].items():
        if sha(root/file) != digest:
            raise ValueError(f"input drift: {file}")
    for file, record in manifest["outputs"].items():
        if sha(folder/file) != record["sha256"]:
            raise ValueError(f"enrollment drift: {file}")


def schedule(root):
    verify_panel(root)
    return list(data.calendar(root))


SEEDS = tuple(range(801, 807))
UPDATES = 300


def plan(panel):
    return plan_summary(schedule(panel))


def plan_summary(cases):
    counts = {v: sum(c["variant"] == v for c in cases)
              for v in ("price_check", "lag1", "lag2")}
    n = sum(counts.values()) * len(SEEDS)
    return dict(cases=counts, seeds=list(SEEDS), updates=UPDATES, units=n,
                fits=n*len(benchmark.ARMS), not_scored={"six-Q/lag2": 7})



def windows(root):
    verify_panel(root)
    return [data.window(root, track, "COL", origin)
            for track, dates in CASES.items() for origin in dates]


def serialize(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def digest(obj):
    return hashlib.sha256(serialize(obj).encode()).hexdigest()


def publish(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = serialize(obj)+"\n"
    if path.exists() and path.read_text() == raw:
        return
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def measure(case, label, seed, steps, widths):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    # Workers never receive realized future targets.
    members, failures = {}, {}
    for arm in benchmark.ARMS:
        try:
            members[arm] = forecast.fit(arm, widths[arm], case, seed, steps=steps)
        except ArithmeticError as exc:
            failures[arm] = str(exc)
    return dict(case=label, seed=seed, members=members, failures=failures)


def run(out=OUTPUT, *, panel=PANEL, workers=1, seeds=tuple(range(6)), steps=300):
    """Exclusive parent writer; retry interrupted jobs, not failed scientific fits."""
    if not 1 <= workers <= 12 or not 1 <= steps <= 300:
        raise ValueError("expected 1–12 workers and 1–300 updates")
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(range(6)):
        raise ValueError("use distinct development seeds 0–5 only")
    return _locked(out, panel, workers, seeds, steps, False)


def run_e1(out, *, panel=PANEL, workers=12):
    """Execute the locked E1 design, never the synthetic studies or a subset."""
    if not 1 <= workers <= 12:
        raise ValueError("expected 1–12 workers")
    if Path(out).resolve().is_relative_to(PRODUCT.resolve()):
        raise ValueError("the E1 output must be separate from the approved pilot")
    return _locked(out, panel, workers, SEEDS, UPDATES, True)


def _locked(out, panel, workers, seeds, steps, full):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_DIRECTORY | os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run(out, panel, workers, seeds, steps, full)
    finally:
        os.close(fd)


def _run(out, panel, workers, seeds, steps, full):
    torch.set_num_threads(1)
    cases = schedule(panel) if full else windows(panel)
    widths, counts = forecast.matched_widths()
    sources = {str(f.relative_to(REPO)): sha(f) for f in sorted((REPO/"src").glob("*/*.py"))}
    stamp = dict(enrollment=LOCK, documents=DOCUMENTS, sources=sources, ladder=dynamics.LADDER, dtype=str(dynamics.DTYPE), seeds=list(seeds), steps=steps, cpu=platform.machine(),
                 torch=str(torch.__version__), numpy=np.__version__, python=platform.python_version(),
                 widths=widths, parameters=counts, threads=1, schedule=CASES, scope="pilot")
    if full:
        stamp.update(scope="v01-e1", schedule=plan_summary(cases),
                     reference_version=classical.VERSION, r_packages=sha(REPO/"tools/forecast-sha256.txt"))
    identity = digest(stamp)
    manifest = out/"manifest.json"
    if manifest.exists():
        if digest(json.loads(manifest.read_text())) != identity:
            raise ValueError("changed input, code or design stamp: choose a fresh pilot directory")
    elif any(out.iterdir()):
        raise ValueError("unidentified pilot directory")
    publish(manifest, stamp)
    start = time.perf_counter()
    if full:
        # Cache deterministic controls once per variant/series/cutoff, never per seed.
        for offset in range(0, len(cases), 32):
            block = cases[offset:offset+32]
            file = out/"references"/f"{offset}.json"
            if file.exists():
                cached = json.loads(file.read_text())
                if cached["stamp"] != identity or cached["offset"] != offset or cached["digest"] != digest(
                        [identity, offset, cached["rows"]]):
                    raise ValueError("invalid reference checkpoint")
                rows = cached["rows"]
            else:
                rows = list(classical.predict(block))
                publish(file, dict(offset=offset, stamp=identity, rows=rows,
                                   digest=digest([identity, offset, rows])))
            for case, refs in zip(block, rows, strict=True):
                case["classical"] = refs
    jobs = {}
    for case in cases:
        label = {k:case[k] for k in ("track","iso","origin","series","cutoff")}
        if full:
            label["variant"] = case["variant"]
        prefix = {k:case[k] for k in ("leads","raw","z","constant")}
        for seed in seeds:
            key = f"{label['track']}-{label['iso']}-{label['origin']}-s{seed}"
            if full:
                key = case["variant"]+"-"+key
            if key in jobs:
                raise ValueError("duplicate pilot key")
            jobs[key] = (prefix, label, seed, steps, widths)
    done = {}
    for path in sorted((out/"runs").glob("*.json")):
        key = path.stem
        record = json.loads(path.read_text())
        checksum = record.pop("digest", None)
        if (key not in jobs or record.get("stamp") != identity or checksum != digest(record)
                or record["case"] != jobs[key][1] or record["seed"] != jobs[key][2]
                or set(record["members"]) | set(record["failures"]) != set(benchmark.ARMS)
                or set(record["members"]) & set(record["failures"])):
            raise ValueError(f"invalid checkpoint {key}")
        done[key] = record

    def save(key, result):
        result["stamp"] = identity
        publish(out/"runs"/(key+".json"), dict(result, digest=digest(result)))
        done[key] = result

    pending = [k for k in jobs if k not in done]
    if pending and workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            tasks = {pool.submit(measure, *jobs[k]): k for k in pending}
            for task in as_completed(tasks):
                save(tasks[task], task.result())
    else:
        for key in pending:
            save(key, measure(*jobs[key]))
    rows = [done[k] for k in jobs]
    summary, tables = benchmark.reduce(cases, rows, full=full)
    for name, records in tables.items():
        publish(out/"tables"/(name+".json"), records)
    _e1_material(out, cases, rows, tables["forecasts"])
    history = [h for r in rows for arm in sorted(r["members"]) for h in r["members"][arm]["history"]]
    if history:
        fit = float(np.mean([abs(h["loss_data"]) for h in history]))
        log = float(np.mean([abs(h["log_scale"]) for h in history]))
        summary["objective"] = dict(loss_data=fit, log_scale=log,
                                    fit_abs_share=fit/(fit+log) if fit+log else None)
    publish(out/"summary.json", dict(summary, stamp=identity, expected_fits=len(jobs)*3,
            tables={name: sha(out/"tables"/(name+".json")) for name in tables}))
    if pending:
        publish(out/"timing.json", dict(seconds=time.perf_counter()-start, workers=workers,
                measured_units=len(pending), resumed=len(jobs)-len(pending), stamp=identity))
    return summary


def _experiment_stamp(config):
    return dict(config=config, documents=DOCUMENTS, sources={str(f.relative_to(REPO)): sha(f)
                                       for f in sorted((REPO/"src").glob("*/*.py"))},
                torch=str(torch.__version__), numpy=np.__version__, python=platform.python_version(),
                threads=1, cpu=platform.machine(), protocol="v01", proposal="r08")


def _block_task(out, arm, b, config, identity):
    key = f"{arm}-{b:02}"

    def freeze(record):
        path = out/"frozen"/(key+".json")
        record["stamp"] = identity
        if path.exists() and json.loads(path.read_text()) != record:
            raise ValueError(f"freeze changed: {key}")
        publish(path, record)
        return digest(record)

    result = synthetic.measure(arm, b, config, freeze)
    result["stamp"] = identity
    return dict(result, digest=digest(result))


def _read_block(out, arm, b, identity):
    key = f"{arm}-{b:02}"
    path = out/"runs"/(key+".json")
    if not path.is_file():
        raise ValueError("missing E2 evidence: "+key)
    record = json.loads(path.read_text())
    checksum = record.pop("digest", None)
    if (checksum != digest(record) or record["stamp"] != identity or record["arm"] != arm
            or record["block"] != b):
        raise ValueError("invalid E2 checkpoint: "+key)
    frozen = None
    if "frozen" in record:
        path = out/"frozen"/(key+".json")
        if not path.is_file():
            raise ValueError("missing freeze: "+key)
        frozen = json.loads(path.read_text())
        if digest(frozen) != record["frozen"] or frozen["stamp"] != identity:
            raise ValueError("invalid freeze: "+key)
    elif not record["failure"]:
        raise ValueError("missing freeze: "+key)
    return record, frozen


def _validate_output(out, stamp, *, read_only=False):
    manifest = out/"manifest.json"
    if manifest.is_file():
        if json.loads(manifest.read_text()) != stamp:
            raise ValueError("changed design or source stamp: choose a fresh output root")
    elif read_only:
        raise ValueError("missing E2 evidence")
    elif out.exists() and any(out.iterdir()):
        raise ValueError("unidentified output directory")
    else:
        publish(manifest, stamp)


def _run_blocks(root, config, workers, replay):
    start = time.perf_counter()
    stamp = _experiment_stamp(config)
    identity = digest(stamp)
    out = root/"e2"
    _validate_output(out, stamp, read_only=replay)
    jobs = [(arm, b) for arm in simulation.ARMS for b in range(config["blocks"])]
    expected = {f"{arm}-{b:02}" for arm, b in jobs}
    for folder in ("frozen", "runs"):
        if any(p.stem not in expected for p in (out/folder).glob("*.json")):
            raise ValueError("unexpected E2 checkpoint")
    if replay:
        return _replay(root, stamp, jobs, start)
    pending = []
    for arm, b in jobs:
        if (out/"runs"/f"{arm}-{b:02}.json").is_file():
            _read_block(out, arm, b, identity)
        else:
            pending.append((arm, b))
    if pending and workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            tasks = {pool.submit(_block_task, out, arm, b, config, identity): (arm, b) for arm, b in pending}
            for task in as_completed(tasks):
                arm, b = tasks[task]
                publish(out/"runs"/f"{arm}-{b:02}.json", task.result())
    else:
        for arm, b in pending:
            publish(out/"runs"/f"{arm}-{b:02}.json", _block_task(out, arm, b, config, identity))
    blocks = [_read_block(out, arm, b, identity)[0] for arm, b in jobs]
    tables = synthetic.e2_tables(blocks)
    for name, records in tables.items():
        publish(out/"tables"/(name+".json"), records)
    for r in blocks:
        if r["systems"] and "illustration" in r["systems"][0]:
            publish(out/"illustrative"/f"{r['arm']}-{r['block']:02}.json",
                    dict(example=r["systems"][0]["illustration"], first_eligible=r["first_eligible"],
                         first_withheld=r["first_withheld"]))
    summary = dict(scope=config["scope"], stamp=identity, blocks=len(blocks), verdict="pending_shared_family",
                   successful_fits=sum(len(r["fits"]) for r in blocks), failed_blocks=len(tables["failures"]),
                   tables={k: sha(out/"tables"/(k+".json")) for k in tables},
                   evidence={p.stem: sha(p) for p in sorted((out/"runs").glob("*.json"))})
    publish(out/"summary.json", summary)
    if pending:
        publish(out/"timing.json", dict(stamp=identity, seconds=time.perf_counter()-start, workers=workers,
            measured_units=len(pending), resumed=len(jobs)-len(pending),
            arm_seconds={a: [r["seconds"] for r in blocks if r["arm"] == a] for a in simulation.ARMS}))
    return summary


def _replay(root, stamp, jobs, start):
    source, out = root/"e2", root/"e3"
    path = source/"summary.json"
    if not path.is_file():
        raise ValueError("missing E2 evidence")
    summary = json.loads(path.read_text())
    blocks, choices = [], []
    for arm, b in jobs:
        if arm == "main":
            key = f"{arm}-{b:02}"
            block, frozen = _read_block(source, arm, b, digest(stamp))
            if summary["evidence"].get(key) != sha(source/"runs"/(key+".json")):
                raise ValueError("changed E2 evidence: "+key)
            blocks.append(block)
            choices.append(frozen)
    stamp = dict(stamp, e2_summary=sha(path))
    _validate_output(out, stamp)
    result, tables, significance = synthetic.replay(blocks, choices)
    for name, records in tables.items():
        publish(out/"tables"/(name+".json"), records)
    publish(out/"significance.json", significance)
    result.update(stamp=digest(stamp), scope=stamp["config"]["scope"],
                  failed_blocks=sum(bool(b["failure"]) for b in blocks),
                  tables={k: sha(out/"tables"/(k+".json")) for k in tables},
                  significance=sha(out/"significance.json"))
    publish(out/"summary.json", result)
    publish(out/"timing.json", dict(seconds=time.perf_counter()-start, workers=1,
                                    measured_units=len(blocks), stamp=result["stamp"]))
    return result


def _synthetic_run(out, workers, rehearsal, representative, replay):
    config = synthetic.design(rehearsal, representative)
    root = Path(out).resolve()
    if not 1 <= workers <= 12 or root.is_relative_to(PRODUCT.resolve()):
        raise ValueError("expected 1–12 workers and output separate from the pilot")
    root.mkdir(parents=True, exist_ok=True)
    fd = os.open(root, os.O_DIRECTORY | os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run_blocks(root, config, workers, replay)
    finally:
        os.close(fd)


def run_e2(out, *, workers=1, rehearsal=False, representative=False):
    return _synthetic_run(out, workers, rehearsal, representative, False)


def run_e3(out, *, workers=1, rehearsal=False, representative=False):
    return _synthetic_run(out, workers, rehearsal, representative, True)


def _e1_material(out, cases, rows, forecasts):
    """Freeze boundary examples by calendar, never by model error."""
    groups = {}
    for c in cases:
        groups.setdefault((c["track"], c["iso"], c.get("variant", "price_check")), []).append(c)
    examples = []
    for (track, iso, variant), group in sorted(groups.items()):
        for idx in sorted({0, len(group)-1}):
            c = group[idx]
            def selected(label):
                return (label["track"], label["iso"], label.get("variant", "price_check"),
                        label["origin"]) == (track, iso, variant, c["origin"])
            examples.append(dict(track=track, iso=iso, variant=variant, origin=c["origin"],
                                 cutoff=c["cutoff"], start=c["start"], prefix=c["raw"].tolist(),
                                 columns=["unemployment_pct", "inflation_yoy", "fx"],
                                 forecasts=[r for r in forecasts if selected(r)],
                                 ph_traces=[dict(seed=r["seed"], trace=r["members"]["ph"]["trace"])
                                            for r in rows if selected(r["case"]) and "ph" in r["members"]]))
    publish(out/"illustrative/forecasts.json", examples)
    histories = []
    for arm in benchmark.ARMS:
        curves = [m[arm]["history"] for m in (r["members"] for r in rows) if arm in m]
        if not curves:
            continue
        for i, points in enumerate(zip(*curves, strict=True), 1):
            point = dict(model=arm, step=i, fits=len(curves))
            for term in ("loss", "loss_data", "log_scale"):
                values = [r[term] for r in points]
                point[term] = float(np.mean(values))
                point[term+"_sd"] = float(np.std(values))
            histories.append(point)
    publish(out/"history.json", histories)
    # Preserve within-case dispersion instead of treating dates as seeds.
    matched = {}
    for row in rows:
        for arm, member in row["members"].items():
            key = (serialize(row["case"]),arm)
            matched.setdefault(key, []).append(member["history"])
    for (case,arm), curves in matched.items():
        columns = ("loss","loss_data","log_scale")
        values = np.asarray([[[h[col] for col in columns] for h in curve] for curve in curves])
        publish(out/"seed-history"/(digest([case,arm])+".json"),
                dict(case=json.loads(case),arm=arm, columns=columns, count=len(curves),
                     mean=values.mean(0).tolist(), sd=values.std(0).tolist()))


def _publish_shared_reports(root):
    """Publish native machine-readable records only from completed stages."""
    sources = {"history-e1.json":"e1/history.json", "history-e2.json":"e2/tables/losses.json",
               "significance.json":"e3/significance.json"}
    for name, source in sources.items():
        publish(root/name, json.loads((root/source).read_text()))


def local_plan(panel=PANEL):
    """Price the whole workload from independent development measurements."""
    for name, expected in DOCUMENTS.items():
        if sha(Path(panel).resolve().parents[1]/name) != expected:
            raise ValueError("changed proposal or protocol: "+name)
    schedule_info = plan(panel)
    raw = REPO/"runtime-evidence.json"
    evidence = json.loads((REPO/"synthetic-timing.json").read_text())
    old = json.loads(raw.read_text())
    if (sha(raw) != evidence["e1_record"] or schedule_info["fits"] != 9810
            or evidence["design"] != synthetic.design(True, True)
            or evidence["runtime"] != {k:v for k,v in _experiment_stamp({}).items()
                                       if k in ("torch", "numpy", "python", "cpu")}
            or evidence.get("coordinator") != sha(Path(__file__))
            or not evidence["kernels"]
            or any(sha(REPO/k) != v for k,v in evidence["kernels"].items())):
        raise ValueError("stale timing evidence; remeasure before scheduling")
    e2, e3 = evidence["e2"], evidence["e3"]
    if (e2["failures"] or e3["failures"] or e2["measured_units"] != 3
            or e3["measured_units"] != 1 or e2["workers"] != 3 or e3["workers"] != 1):
        raise ValueError("incomplete development timing")
    # Replace the earlier synthetic proxies; do not add the same work twice.
    e1 = max(r["neural_seconds"]+r["r_seconds"] for r in old["scenarios"])
    # Account for all three arm runtimes even though workers run concurrently.
    arms = sum(e2["arm_seconds"][a][0] for a in simulation.ARMS)
    overhead = max(0., e2["process_seconds"]-max(v[0] for v in e2["arm_seconds"].values()))
    blocks = synthetic.design(False, False)["blocks"]
    stages = dict(e1=e1, e2=(arms+overhead)*blocks, e3=e3["process_seconds"]*blocks,
                  reporting=evidence["reporting_seconds"])
    if not all(0 < t < float("inf") for t in stages.values()):
        raise ValueError("invalid timing measurements")
    upper = sum(stages.values())*1.2
    return dict(stage_seconds=stages, upper_seconds=upper, limit_seconds=7*3600,
                within_budget=upper < 7*3600, margin=.20, workers=dict(e1=12, e2=3, e3=1),
                e1_design=schedule_info, e2_blocks_per_arm=blocks, e3_fits=0,
                includes="local computational stages; not manual review or manuscript preparation")


def all_local(out, *, panel=PANEL, workers=12, rehearsal=False, representative=False):
    """Coordinate one bounded campaign. No implicit partial run or remote fallback."""
    root = Path(out).resolve()
    if root.is_relative_to(PRODUCT.resolve()) or not 1 <= workers <= 12:
        raise ValueError("expected 1–12 workers and a separate campaign root")
    config = synthetic.design(rehearsal, representative)
    prior = root/"campaign.json"
    if prior.exists() and json.loads(prior.read_text()).get("scope") != config["scope"]:
        raise ValueError("incompatible campaign scope")
    if not rehearsal:
        if workers != 12:
            raise ValueError("the measured local schedule requires 12 E1 workers")
        estimate = local_plan(panel)
        if not 0 < estimate["upper_seconds"] < 7*3600:
            raise ValueError("local budget requires a complete estimate below seven hours")
    else:
        estimate = None
    root.mkdir(parents=True, exist_ok=True)
    with (root/".campaign.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = root/"campaign.json"
        campaign = dict(scope=config["scope"], design=config, enrollment=LOCK,
                        workers=workers, stamp=digest(_experiment_stamp(config)), estimate=estimate)
        if marker.exists():
            if json.loads(marker.read_text()) != campaign:
                raise ValueError("incompatible campaign; use a new output root")
        elif any(p.name != ".campaign.lock" for p in root.iterdir()):
            raise ValueError("not an empty or previously admitted campaign directory")
        publish(marker, campaign)
        if rehearsal:
            e1 = run(root/"e1", panel=panel, workers=workers,
                     seeds=tuple(range(6)) if representative else (0,), steps=300 if representative else 1)
        else:
            e1 = run_e1(root/"e1", panel=panel, workers=workers)
        flags = dict(rehearsal=rehearsal, representative=representative)
        e2 = run_e2(root, workers=min(3, workers), **flags)
        e3 = run_e3(root, workers=1, **flags)
        _publish_shared_reports(root)
        failed = e1["failed_fits"] or e2["failed_blocks"] or e3["failed_blocks"]
        record = dict(status="failed" if failed else "complete", scope=config["scope"],
                      e1=e1, e2=e2, e3=e3, design=digest(campaign))
        publish(root/"campaign-summary.json", record)
        return record


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--plan-e1", action="store_true", help="validate the v01 calendar and print counts without fitting")
    mode.add_argument("--e1", action="store_true", help="run every v01 E1 case; requires explicit output outside pilot")
    mode.add_argument("--all-local", action="store_true", help="sequence E1, E2 and E3 under the measured local limit")
    mode.add_argument("--assess-e1", choices=("accepted","rejected"), help="record an external dependence decision for OUT/e1")
    cli.add_argument("--reason", help="rationale for --assess-e1")
    mode.add_argument("--render", action="store_true", help="render checked local campaign records, no fitting")
    mode.add_argument("--ingest", action="store_true", help="archive a completed full campaign separately from the pilot")
    mode.add_argument("--plan-local", action="store_true", help="check the seven-hour budget without fitting")
    mode.add_argument("--e2", action="store_true", help="simulate all v01 blocks and freeze primary policies")
    mode.add_argument("--e3", action="store_true", help="replay E2 from the same campaign root; no refits")
    cli.add_argument("--rehearsal", action="store_true", help="E2, E3 or --all-local: development seeds, never campaign results")
    cli.add_argument("--representative", action="store_true", help="full-size development block with --rehearsal")
    cli.add_argument("--out", type=Path, help="new or matching output directory (default: pilot only)")
    cli.add_argument("--panel", type=Path, default=PANEL, help="frozen panel-r08 input directory")
    cli.add_argument("--workers", type=int, default=1, help="local processes (1–12); one CPU thread each")
    args = cli.parse_args()
    if args.reason and not args.assess_e1:
        cli.error("--reason applies only to --assess-e1")
    if args.assess_e1 or args.render or args.ingest:
        if not args.out or args.rehearsal or args.representative:
            cli.error("post-run operations require --out and no rehearsal options")
        from . import reporting
        if args.assess_e1:
            if not args.reason:
                cli.error("--assess-e1 requires --reason")
            result = reporting.adjudicate(args.out/"e1", args.assess_e1, args.reason)
        else:
            result = (reporting.render if args.render else reporting.ingest)(args.out)
        print(serialize(result))
        return
    if args.plan_local:
        if args.representative or args.rehearsal:
            cli.error("the full budget cannot be estimated from a short rehearsal")
        print(serialize(local_plan(args.panel)))
        return
    if args.all_local:
        if not args.out or (args.representative and not args.rehearsal):
            cli.error("--all-local requires --out; --representative also requires --rehearsal")
        status = all_local(args.out, panel=args.panel, workers=args.workers,
                           rehearsal=args.rehearsal, representative=args.representative)
        print(serialize(status))
        if status["status"] != "complete":
            raise SystemExit("Campaign has failures; retain the recorded evidence.")
        return
    if args.e2 or args.e3:
        if not args.out or (args.representative and not args.rehearsal):
            cli.error("E2/E3 require --out; --representative also requires --rehearsal")
        run_stage = run_e2 if args.e2 else run_e3
        result = run_stage(args.out, workers=args.workers, rehearsal=args.rehearsal,
                           representative=args.representative)
        print(serialize(result))
        if result["failed_blocks"]:
            raise SystemExit("Synthetic blocks failed. Inspect e2/tables/failures.json; do not replace seeds.")
        return
    if args.rehearsal or args.representative:
        cli.error("synthetic rehearsal options require --e2 or --e3")
    if args.plan_e1:
        print(serialize(plan(args.panel)))
        return
    if args.e1 and not args.out:
        cli.error("--e1 requires --out")
    execute = run_e1 if args.e1 else run
    summary = execute(args.out or OUTPUT, panel=args.panel, workers=args.workers)
    print(serialize(summary))
    if summary["failed_fits"]:
        stage = "E1" if args.e1 else "Pilot"
        raise SystemExit(f"{stage} has failures. Inspect tables/failures.json; do not replace seeds.")


if __name__ == "__main__":
    main()


def rehearse():
    """Smith local step: run the checked notebook with this repository's interpreter."""
    import subprocess
    import sys
    env = dict(os.environ, PATH=str(REPO/".venv/bin")+os.pathsep+os.environ["PATH"],
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook",
                    "--execute", "--inplace", "--ExecutePreprocessor.timeout=1100",
                    "probe.ipynb"], cwd=PRODUCT/"Notebooks", env=env, check=True)
