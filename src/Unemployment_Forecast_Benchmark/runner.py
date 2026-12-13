"""Isolated pilot and locked E1 schedules. Default command remains pilot-only."""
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

from Unemployment_Forecast import data, dynamics, forecast
from . import benchmark, classical

REPO = Path(__file__).resolve().parents[2]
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
    stamp = dict(enrollment=LOCK, sources=sources, ladder=dynamics.LADDER, dtype=str(dynamics.DTYPE), seeds=list(seeds), steps=steps, cpu=platform.machine(),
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


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--plan-e1", action="store_true", help="validate the v01 calendar and print counts without fitting")
    mode.add_argument("--e1", action="store_true", help="run every v01 E1 case; requires explicit output outside pilot")
    cli.add_argument("--out", type=Path, help="new or matching output directory (default: pilot only)")
    cli.add_argument("--panel", type=Path, default=PANEL, help="frozen panel-r08 input directory")
    cli.add_argument("--workers", type=int, default=1, help="local processes (1–12); one CPU thread each")
    args = cli.parse_args()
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
