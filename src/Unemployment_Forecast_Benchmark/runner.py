"""Local steps of the proof of concept: one notebook per experiment, executed with this interpreter."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from . import benchmark, experiments

REPO = Path(__file__).resolve().parents[2]
PRODUCT = REPO / "Unemployment-Forecast"
RESULTS = PRODUCT / "Results"


def output(name):
    return RESULTS / name


def run(names=benchmark.EXPERIMENTS, scale=None):
    """Compute the named experiments in order and return the reduced summary."""
    unknown = [n for n in names if n not in benchmark.EXPERIMENTS]
    if unknown:
        raise ValueError(f"unknown experiment {unknown}")
    for name in names:
        getattr(experiments, name)(output(name), scale=scale)
    return summary()


def summary():
    records = {n: json.loads((output(n) / "summary.json").read_text())
               for n in benchmark.EXPERIMENTS if (output(n) / "summary.json").is_file()}
    return benchmark.reduce(records)


def rehearse(name, product=PRODUCT):
    """Smith local step: execute `<product>/Notebooks/<name>.ipynb` with this repository's interpreter."""
    env = dict(os.environ, PATH=str(REPO / ".venv/bin") + os.pathsep + os.environ["PATH"],
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                    "--inplace", "--ExecutePreprocessor.timeout=1100", f"{name}.ipynb"],
                   cwd=Path(product) / "Notebooks", env=env, check=True)


def e5():
    rehearse("e5")


def e6():
    rehearse("e6")


def e7():
    rehearse("e7")


def e8():
    rehearse("e8")


def e9():
    rehearse("e9")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("experiments", nargs="*", default=list(benchmark.EXPERIMENTS))
    args = cli.parse_args()
    print(json.dumps(run(args.experiments), sort_keys=True))


if __name__ == "__main__":
    main()
