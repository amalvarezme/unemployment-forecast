"""The full run manifest of protocol v04, one per experiment.

v04 "Report sequence": "Store a full run manifest, model versions, split hashes,
release calendar, ordered masks, exact seeds, controls, unrounded P/E/U
predictions, errors, handling of abstention, per-seed checkpoints and per-epoch
logs." and "No hyperparameter search": "Include failed runs, convergence,
parameter counts, compute time and peak memory."

`Run` collects them while an experiment computes and writes
`<out>/manifest.json`; checkpoints, logs and predictions go under `<out>/runs/`,
which the dashboard does not count among the shown files. A fit that raises is
kept as a failed run with its error rather than dropped.
"""
from __future__ import annotations

import hashlib
import json
import platform
import resource
import subprocess
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch as t

from Unemployment_Forecast_Full import __implementation__, report_digest

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v04.md",
    "sections": ["E5", "E6", "E7", "E8", "E9"],
    "experiments": ["E5", "E6", "E7", "E8", "E9"],
    "invariants": ["failed_runs_are_kept_with_their_error", "predictions_are_unrounded_and_traceable"],
}

REPO = Path(__file__).resolve().parents[2]


def _sha(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux reports KiB


def environment():
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    import statsmodels

    return dict(python=platform.python_version(), torch=t.__version__, numpy=np.__version__,
                statsmodels=statsmodels.__version__, platform=platform.platform(), device="cpu",
                threads=t.get_num_threads(), dtype=str(t.get_default_dtype()), commit=git("rev-parse", "HEAD"),
                dirty=bool(git("status", "--porcelain")), sources_sha256=report_digest.source_digest(REPO, ""))


def file_sha256(path):
    path = Path(path)
    if path.is_dir():
        digest = hashlib.sha256()
        for item in sorted(p for p in path.rglob("*") if p.is_file()):
            digest.update(str(item.relative_to(path)).encode())
            digest.update(item.read_bytes())
        return digest.hexdigest()
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Run:
    """The manifest of one experiment's run, written to `<out>/manifest.json`."""

    def __init__(self, experiment, out, scale):
        self.out = Path(out)
        self.started = time.perf_counter()
        self.record = dict(experiment=experiment, scale={k: list(v) if isinstance(v, tuple) else v
                                                         for k, v in dict(scale).items()},
                           seeds=list(scale.get("seeds", ())), national_seeds=list(scale.get("national_seeds", ())),
                           memory_scope="process high-water mark through each observation",
                           started_at=datetime.now(timezone.utc).isoformat(), environment=environment(),
                           model_versions=dict(__implementation__["revision"]), inputs=[], split_hashes={},
                           release_calendar=[], ordered_masks=None, controls=[], abstention=None, runs=[])

    def inputs(self, **paths):
        """The source files actually read, with their hashes."""
        for name, path in paths.items():
            if path is not None and Path(path).exists():
                self.record["inputs"].append(dict(name=name, path=str(path), sha256=file_sha256(path)))

    def splits(self, parts):
        hashes = {name: dict(count=len(keys), sha256=_sha([list(k) if isinstance(k, tuple) else k for k in keys]))
                  for name, keys in parts.items()}
        self.record["split_hashes"].update(hashes)
        return hashes

    def calendar(self, entries):
        self.record["release_calendar"] = [list(e) for e in entries]

    def masks(self, bank):
        bank = np.asarray(bank, dtype=bool)
        self.record["ordered_masks"] = dict(count=len(bank), masks=bank.astype(int).tolist(), sha256=_sha(bank.tolist()))

    def controls(self, names):
        self.record["controls"] = list(names)

    def abstention(self, policy):
        self.record["abstention"] = policy

    def fit(self, name, call, *, encoder=None, arm=None, seed=None, model=None, selected=None, log=None):
        """Run one fit, recording time, peak memory, parameters, convergence, checkpoint and log.

        `model`, `selected` and `log` read the network, the selected epoch and the
        per-epoch rows from what `call` returned. A fit that raises is recorded as
        failed and returns None.
        """
        start = time.perf_counter()
        entry = dict(name=name, encoder=encoder, arm=arm, seed=seed)
        try:
            result = call()
        except Exception as error:  # a failed run is evidence too
            entry.update(status="failed", error="".join(traceback.format_exception_only(error)).strip(),
                         seconds=time.perf_counter() - start, peak_rss_mb=_peak_rss_mb())
            self.record["runs"].append(entry)
            return None
        entry.update(status="ok", seconds=time.perf_counter() - start, peak_rss_mb=_peak_rss_mb())
        net = model(result) if model else None
        if net is not None:
            entry["parameters"] = int(sum(p.numel() for p in net.parameters()))
            checkpoint = Path("runs/checkpoints") / f"{name}.pt"
            (self.out / checkpoint).parent.mkdir(parents=True, exist_ok=True)
            t.save(net.state_dict(), self.out / checkpoint)
            entry.update(checkpoint=str(checkpoint), checkpoint_sha256=file_sha256(self.out / checkpoint))
        rows = log(result) if log else None
        if rows:
            path = Path("runs/logs") / f"{name}.json"
            self._publish(path, rows)
            best = min(r["val_loss"] for r in rows)
            entry.update(log=str(path), epochs=len(rows), final_loss=rows[-1].get("loss", rows[-1].get("loss_data")),
                         best_validation=best, improving_at_last_epoch=rows[-1]["val_loss"] == best)
        if selected:
            entry["selected_epoch"] = int(selected(result))
        self.record["runs"].append(entry)
        return result

    def predictions(self, name, ids, matrix, *, target=None, source=None, fmt="json"):
        """Unrounded P/E/U per row with its id, the raw source it derives from and its errors.

        `fmt="npz"` writes the same columns as float64 arrays (ids as strings) for
        the linked panels, whose thousands of rows per fit would bloat a JSON file.
        """
        matrix = np.asarray(matrix, dtype=float)
        if fmt == "npz":
            path = Path("runs/predictions") / f"{name}.npz"
            (self.out / path).parent.mkdir(parents=True, exist_ok=True)
            columns = dict(id=np.array([k if isinstance(k, str) else " ".join(map(str, k)) for k in ids]),
                           source=np.array(source or name), P=matrix[:, 0], E=matrix[:, 1], U=matrix[:, 2])
            if target is not None:
                columns.update({f"error_{c}": matrix[:, j] - np.asarray(target)[:, j] for j, c in enumerate("PEU")})
            np.savez_compressed(self.out / path, **columns)
            self.record.setdefault("predictions", []).append(str(path))
            return path
        rows = []
        for i, key in enumerate(ids):
            row = dict(id=key if isinstance(key, str) else list(key), source=source or name,
                       P=float(matrix[i, 0]), E=float(matrix[i, 1]), U=float(matrix[i, 2]))
            if target is not None:
                row.update({f"error_{c}": float(matrix[i, j] - target[i, j]) for j, c in enumerate("PEU")})
            rows.append(row)
        path = Path("runs/predictions") / f"{name}.json"
        self._publish(path, rows)
        self.record.setdefault("predictions", []).append(str(path))
        return path

    def _publish(self, relative, payload):
        from Unemployment_Forecast_Benchmark.experiments import publish

        publish(self.out / relative, payload)

    def _shared_checkpoints(self):
        """Verify repeated linked fits against already recorded upstream steps, never future runs."""
        upstream = {"E7": ("e6",), "E8": ("e6", "e7")}
        verified = {}
        for step in upstream.get(self.record["experiment"], ()):
            path = self.out.parent / step / "manifest.json"
            if not path.is_file():
                continue  # standalone run: no matching claim
            previous = {r["name"]: r for r in json.loads(path.read_text())["runs"]}
            verified[step] = {}
            for entry in self.record["runs"]:
                name = entry["name"]
                if entry["arm"] not in ("v4-joint", "v3-primary") or entry["status"] != "ok":
                    continue
                old = previous.get(name)
                if not old or old["status"] != "ok":
                    continue
                digest = entry["checkpoint_sha256"]
                if old["checkpoint_sha256"] != digest or file_sha256(path.parent / old["checkpoint"]) != digest:
                    raise ValueError(f"Shared checkpoint mismatch: {step}/{name}")
                verified[step][name] = digest
        return verified

    def write(self):
        self.record["shared_checkpoints"] = self._shared_checkpoints()
        self.record.update(seconds=time.perf_counter() - self.started, peak_rss_mb=_peak_rss_mb(),
                           failed_runs=sum(r["status"] == "failed" for r in self.record["runs"]))
        self._publish("manifest.json", self.record)
        return self.out / "manifest.json"
