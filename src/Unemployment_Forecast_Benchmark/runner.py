"""Run only the reduced, retrospective Colombia rehearsal for r08 / v01."""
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
from . import benchmark

REPO = Path(__file__).resolve().parents[2]
PRODUCT = REPO/"Unemployment-Forecast"
PANEL = REPO.parents[1]/"datasets/panel-r08"
OUTPUT = PRODUCT/"Results/e1"
LOCK = "bc3a2436f15d09d76417fce5c10586a877f7f503389d0e43396331ab6884931c"
# Boundary dates exercise expanding history, not a sample for inference.
CASES = {"COL-M": ("2014-01", "2020-12"), "four-Q": ("2016-Q4", "2020-Q4"),
         "six-Q": ("2016-Q4", "2018-Q4")}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def windows(root):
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
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_DIRECTORY | os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run(out, panel, workers, seeds, steps)
    finally:
        os.close(fd)


def _run(out, panel, workers, seeds, steps):
    torch.set_num_threads(1)
    cases = windows(panel)
    widths, counts = forecast.matched_widths()
    sources = {str(f.relative_to(REPO)): sha(f) for f in sorted((REPO/"src").glob("*/*.py"))}
    stamp = dict(enrollment=LOCK, sources=sources, ladder=dynamics.LADDER, dtype=str(dynamics.DTYPE), seeds=list(seeds), steps=steps, cpu=platform.machine(),
                 torch=str(torch.__version__), numpy=np.__version__, python=platform.python_version(),
                 widths=widths, parameters=counts, threads=1, schedule=CASES, scope="pilot")
    identity = digest(stamp)
    manifest = out/"manifest.json"
    if manifest.exists():
        if digest(json.loads(manifest.read_text())) != identity:
            raise ValueError("changed input, code or design stamp: choose a fresh pilot directory")
    elif any(out.iterdir()):
        raise ValueError("unidentified pilot directory")
    publish(manifest, stamp)
    jobs = {}
    for case in cases:
        label = {k:case[k] for k in ("track","iso","origin","series","cutoff")}
        prefix = {k:case[k] for k in ("leads","raw","z","constant")}
        for seed in seeds:
            key = f"{label['track']}-{label['iso']}-{label['origin']}-s{seed}"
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
    start = time.perf_counter()
    if pending and workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            tasks = {pool.submit(measure, *jobs[k]): k for k in pending}
            for task in as_completed(tasks):
                save(tasks[task], task.result())
    else:
        for key in pending:
            save(key, measure(*jobs[key]))
    rows = [done[k] for k in jobs]
    summary, tables = benchmark.reduce(cases, rows)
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
    cli.add_argument("--out", type=Path, default=OUTPUT, help="new or matching pilot output directory")
    cli.add_argument("--panel", type=Path, default=PANEL, help="frozen panel-r08 input directory")
    cli.add_argument("--workers", type=int, default=1, help="local processes (1–12); one CPU thread each")
    args = cli.parse_args()
    summary = run(args.out, panel=args.panel, workers=args.workers)
    print(serialize(summary))
    if summary["failed_fits"]:
        raise SystemExit("Pilot has failures. Inspect tables/failures.json; do not replace seeds.")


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
