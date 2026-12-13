"""Post-run reporting, independent of training and the synthetic test family."""
import json
import fcntl
from pathlib import Path
import shutil

from . import benchmark
from .runner import PRODUCT, publish, sha


def _read(path):
    return json.loads(path.read_text())


def adjudicate(folder, decision, reason):
    """A manual dependence assessment must not be inferred from a good score."""
    if decision not in ("accepted","rejected") or not reason.strip():
        raise ValueError("state the dependence assessment and its rationale")
    folder = Path(folder)
    summary = _read(folder/"summary.json")
    path = folder/"tables/forecasts.json"
    if summary["scale"] != "v01-e1" or sha(path) != summary["tables"]["forecasts"]:
        raise ValueError("pilot or changed E1 evidence")
    record = folder/"dependence.json"
    with (folder/".assessment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ruling = dict(decision=decision, reason=reason, forecasts=sha(path))
        if record.exists() and _read(record)["assessment"] != ruling:
            raise ValueError("a different assessment is already recorded")
        result = benchmark.primary_inference(_read(path), dependence_ok=decision=="accepted")
        out = dict(assessment=ruling, inference=result)
        publish(record, out)
        reports = []
        for row in result.get("contrasts", []):
            reports.append(dict(row, hypothesis="H1", experiment="E1", test="paired moving-block",
                                correction="Holm", statistic=row["effect_size"], alpha=.05,
                                effect_size_name="mean paired MASE difference", n=result["n"]))
        publish(folder/"significance.json", reports)
        return out


def render(root):
    from .figures import render as draw
    root = Path(root)
    if not (root/"campaign-summary.json").is_file():
        raise ValueError("campaign is incomplete")
    for stage in ("e1", "e2", "e3"):
        summary = _read(root/stage/"summary.json")
        for key, expected in summary["tables"].items():
            if sha(root/stage/"tables"/(key+".json")) != expected:
                raise ValueError("changed table: "+key)
    draw(root, root/"figures")
    return sorted(f.name for f in (root/"figures").glob("*.pdf"))


def ingest(root):
    """Copy checked evidence into a separate full-run namespace, never over the PoC."""
    root = Path(root).resolve()
    summary = _read(root/"campaign-summary.json")
    if summary["scope"]!="v01" or summary["status"] != "complete":
        raise ValueError("requires a completed full run")
    for stage in ("e1","e2","e3"):
        record = _read(root/stage/"summary.json")
        if any(summary[stage].get(k) != v for k,v in record.items() if k in summary[stage]):
            raise ValueError("changed stage summary")
        for name, digest in record["tables"].items():
            if sha(root/stage/"tables"/(name+".json")) != digest:
                raise ValueError("changed stage table")
    if sha(root/"significance.json") != summary["e3"]["significance"]:
        raise ValueError("changed joint family")
    target = PRODUCT/"Results/full-v01"
    if target.exists() or root.is_relative_to(PRODUCT.resolve()) or PRODUCT.resolve().is_relative_to(root):
        raise ValueError("unsafe or existing results destination")
    if any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("links not permitted in a campaign archive")
    staging = target.with_name("full-v01.partial")
    shutil.copytree(root, staging, ignore=shutil.ignore_patterns("*.lock"))
    staging.rename(target)
    return str(target)
