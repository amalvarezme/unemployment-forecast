"""Held-out evaluation of experiments protocol v05 (E10-E15) on the frozen hybrid of proposal r25.

The model, its comparators and every rule are the development pipeline in datasets/mixed-panel, imported
unchanged (`check_model_code` pins its files to the last development run). This module only:

- points the pipeline at the frozen v05 download (raw-v05/) and raises the target cutoff from 2023 Q1 to
  2026 Q1, so the held-out folds 2023, 2024 and 2025 build their targets (2023 Q1 to 2025 Q4, the last
  quarter published for all 28 economies) and nothing later;
- records, without changing them, the per-term losses of Ec. 5 per epoch, the inner-validation MAE per
  epoch and the Shapley efficiency residual per forecast;
- writes the runs into the product folder and computes the reports of E10-E15 by the published v05 rules.

Commands (target interpreter, from the repository root, with PYTHONPATH=src):
    python -m Unemployment_Forecast.heldout check              model-code and frozen-input checks (read-only)
    python -m Unemployment_Forecast.heldout replay  OUT        development fold 2022 rerun, compared with development
    python -m Unemployment_Forecast.heldout probe              timing probe on fold 2023 (no held-out target built)
    python -m Unemployment_Forecast.heldout run --authorization "<operator words>" [--jobs 3]
                                                               the single held-out run (folds in parallel processes)
    python -m Unemployment_Forecast.heldout run --authorization "<words>" --fault "<cause>"
                                                               rerun only folds that did not finish, cause recorded
    python -m Unemployment_Forecast.heldout report             E10-E15 tables, significance rows and figures
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

__provenance__ = {
    "revision": "research-concept-hamiltonian-informed-neural-forecasting-of-unemployment-r25.md",
    "sections": ["E10", "E11", "E12", "E13", "E14", "E15"],
    "experiments": ["E10", "E11", "E12", "E13", "E14", "E15"],
    "equations": ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11"],
    "invariants": ["targets_inside_test_window", "model_code_matches_development",
                   "shapley_efficiency_within_tolerance", "contrasts_have_both_bootstraps",
                   "development_fold_replays_identically"],
}

ROOT = Path(__file__).resolve().parents[4]
PIPELINE = ROOT / "datasets" / "mixed-panel"
RAW = PIPELINE / "raw-v05"
PRODUCT = Path(__file__).resolve().parents[2] / "Unemployment-Forecast-Heldout"
RESULTS = PRODUCT / "Results"
FOLDS = (2023, 2024, 2025)
WINDOW = (2023 * 4, 2026 * 4)          # target quarter indices scored: 2023 Q1 .. 2025 Q4
DEV_CUTOFF = 2023 * 4
MODEL_FILES = ("arch.py", "covid.py", "final.py", "graph.py", "lstnet.py", "mixed.py", "posthoc.py", "seasonal.py",
               "sources.py")
FROZEN_RUN = PIPELINE / "Results" / "final0-fullweight" / "2022" / "run.json"
DEV_RESULTS = None                     # development results read beside a run; None: the frozen pipeline's own
GROUPS = ("Europe", "Balkans", "Pacific Alliance", "Other Latin America")
FIVE = ("FIN", "COL", "TUR", "PER", "SRB")               # fixed by r25 on development data, never re-chosen
EFFICIENCY_TOL = 1e-6
#: Readings v05 leaves to the operator (the protocol contradicts itself or does not order its rules); None until
#: the operator records them, and a verdict that depends on one is reported as owed.
#: Operator, 2026-12-18, before the held-out run: H12 "Entrenado hasta 2022 (Recommended)"; E13 "Literal: inconclusive
#: (Recommended)". The other reading of each is still computed and reported beside it.
DECISIONS = {"h12_model": "through-2022",   # "through-2022" (v05 hypothesis, r25) or "fold-2022" (v05 protocol paragraph)
             "e13_combination": "literal"}  # "literal" (a plane under ten economies makes H10 inconclusive) or
                                            # "per-plane" (that plane counts as not meeting; all four needed to support)
#: Development results the committed code does not reproduce, measured by the fold-2022 replay (2026-12-18).
KNOWN_REPLAY_DIFFERENCES = {
    "local linear, per country": "Results/rolling was written at 22:07 on 2026-12-17 by an uncommitted mixed.py; the "
    "first committed version (0a80899, 22:25) moves 324 of 418 fold-2022 forecasts by at most 0.074 pp (mean 0.003 pp; "
    "MAE h3 0.7369 against 0.7366, h4 0.9306 against 0.9285). The held-out run uses the committed code, the same at "
    "the development cutoff and at the v05 cutoff.",
}
ALPHA = 0.05
HYBRID = ("runs", "predictions.csv", "final")
CONTRASTS = (  # (comparison, label, comparator file, comparator model, horizon) -- v05 E10, seven confirmatory
    ("E10-H8-local-linear-h3", "Local linear h3", "comparators.csv", "local linear, per country", 3),
    ("E10-H8-local-linear-h4", "Local linear h4", "comparators.csv", "local linear, per country", 4),
    ("E10-H8-ridge-country-h3", "Ridge with country effects h3", "comparators.csv", "pooled ridge", 3),
    ("E10-H8-ridge-country-h4", "Ridge with country effects h4", "comparators.csv", "pooled ridge", 4),
    ("E10-H8-ridge-seasonal-h3", "Ridge with country seasonal effects h3", "comparators.csv",
     "pooled ridge + country seasonal effects", 3),
    ("E10-H8-ridge-seasonal-h4", "Ridge with country seasonal effects h4", "comparators.csv",
     "pooled ridge + country seasonal effects", 4),
    ("E10-H8-lstnet-h1", "Pooled LSTNet h1", "comparators.csv", "LSTNet (pooled)", 1),
)
FACTORIAL = ("attention + ridge", "LSTNet core + ridge", "attention + highway", "LSTNet core + highway")
SECONDARY = tuple([(f"E10-persistence-h{h}", f"Persistence h{h}", "comparators.csv", "persistence", h) for h in (1, 2, 3, 4)] +
                  [(f"E10-seasonal-naive-h{h}", f"Seasonal naive h{h}", "comparators.csv", "seasonal naive", h) for h in (1, 2, 3, 4)] +
                  [("E10-sarima-h1", "SARIMA regression h1", "comparators.csv", "SARIMA regression, per country (h=1)", 1)] +
                  [(f"E10-lstnet-h{h}", f"Pooled LSTNet h{h}", "comparators.csv", "LSTNet (pooled)", h) for h in (2, 3, 4)] +
                  [(f"E10-factorial-{a.replace(' + ', '-').replace(' ', '-').lower()}-h{h}", f"{a} h{h}", "factorial.csv", a, h)
                   for a in FACTORIAL for h in (1, 2, 3, 4)])
#: Example economies of E10 (c) and E14: per group, the lower median of the fold-2022 seasonal amplitude of the
#: development run, fixed before the held-out run (`examples()` recomputes and a test compares).
EXAMPLES = {"Europe": "SVN", "Balkans": "MNE", "Pacific Alliance": "CHL", "Other Latin America": "DOM"}
FORECASTERS = (("Hybrid", "predictions.csv", "final"), ("Pooled LSTNet", "comparators.csv", "LSTNet (pooled)"),
               ("Ridge with country seasonal effects", "comparators.csv", "pooled ridge + country seasonal effects"),
               ("Ridge with country effects", "comparators.csv", "pooled ridge"),
               ("Local linear", "comparators.csv", "local linear, per country"),
               ("SARIMA regression", "comparators.csv", "SARIMA regression, per country (h=1)"),
               ("Seasonal naive", "comparators.csv", "seasonal naive"),
               ("Persistence", "comparators.csv", "persistence"))


def dev_results() -> Path:
    """The development runs (folds 2012-2022) read for calibration, E12 and E14; E23 points them at its GDP runs."""
    return PIPELINE / "Results" if DEV_RESULTS is None else Path(DEV_RESULTS)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- frozen inputs and code

def check_model_code() -> dict:
    """Model files of the pipeline against the hashes the last development run recorded (r25 freeze)."""
    frozen = json.loads(FROZEN_RUN.read_text())["code"]
    now = {f: sha256(PIPELINE / f) for f in MODEL_FILES}
    return dict(ok=all(frozen.get(f) == h for f, h in now.items()), files=now,
                differ=[f for f, h in now.items() if frozen.get(f) != h])


def check_frozen_inputs() -> dict:
    """The v05 download against the development snapshots, and the panel rebuilt from raw-v05."""
    new = {x["file"]: x["sha256"] for x in json.loads((RAW / "manifest.json").read_text())["sources"]}
    old = {x["file"]: x["sha256"] for x in json.loads((PIPELINE / "raw" / "manifest.json").read_text())["sources"]}
    flows = json.loads((ROOT / "datasets/international-labour-flows/eurostat_raw/manifest.json").read_text())["sha256"]
    ilostat_same = all(new.get(f) == h for f, h in old.items())
    if str(PIPELINE) not in sys.path:
        sys.path.insert(0, str(PIPELINE))
    import build
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "raw").symlink_to(RAW)
        here, build.HERE = build.HERE, Path(tmp)
        try:
            build.main()
        finally:
            build.HERE = here
        panel_same = sha256(Path(tmp) / "panel.csv") == sha256(PIPELINE / "panel.csv")
    return dict(ilostat_identical=ilostat_same, flows_identical=new.get("flows/lfsi_long_q.json.gz") == flows,
                panel_rebuilt_identical=panel_same, eurostat={f: h for f, h in new.items() if f.startswith("eurostat/")},
                manifest_sha256=sha256(RAW / "manifest.json"))


# ---------------------------------------------------------------- the pipeline, imported unchanged

def pipeline(cutoff: int) -> SimpleNamespace:
    """Import the development modules with the target cutoff set before any data is read."""
    if str(PIPELINE) not in sys.path:
        sys.path.insert(0, str(PIPELINE))
    os.environ["MIXED_PANEL_EUROSTAT_RAW"] = str(RAW / "eurostat")
    import mixed as m
    m.CUTOFF = cutoff
    import arch
    import final
    import lstnet
    import posthoc as ph
    import seasonal as sz
    import torch
    return SimpleNamespace(m=m, arch=arch, final=final, lstnet=lstnet, ph=ph, sz=sz, torch=torch)


class Recorder:
    """Observes training and attribution without changing either: per-epoch Ec. 5 terms, inner-validation
    MAE, and per-forecast Shapley efficiency. Restores every patched name on exit."""

    def __init__(self, ns, source="hybrid"):
        self.ns, self.source, self.fits, self.cur, self.pending = ns, source, [], None, None
        self.efficiency, self.masking = 0.0, 0.0
        self.nets = []                                   # (seed, start, arm, net) of every refit, in call order

    def __enter__(self):
        ns, rec = self.ns, self
        arch, ph, m, torch = ns.arch, ns.ph, ns.m, ns.torch
        self._fit, self._mae, self._backward, self._shapley = arch.fit, m.masked_mae, torch.Tensor.backward, ph.shapley
        penalty = arch.ArchNet.penalty

        def fit(d, tr, y_tr, va, y_va, stats, seed, W0, epochs, arm, init=True, cw=None):
            rec.cur = dict(source=rec.source, arm=str(arm), seed=int(seed), phase="inner" if va is not None else "refit",
                           init=bool(init), epochs=[])
            try:
                out = rec._fit(d, tr, y_tr, va, y_va, stats, seed, W0, epochs, arm, init=init, cw=cw)
                if va is None:
                    rec.nets.append((int(seed), "data" if init else "zero", str(arm), out[0]))
                return out
            finally:
                rec.fits.append(rec.cur)
                rec.cur = None

        def recorded_penalty(net):
            p = penalty(net)
            if rec.cur is not None and net.training:
                with torch.no_grad():
                    rec.pending = dict(embedding=float(.01 * net.country.weight.square().mean()),
                                       seasonal_deviation=float(net.lam * net.D.square().mean()),
                                       group_pattern=float(.01 * net.G.square().mean()))
            return p

        def backward(tensor, *a, **k):
            if rec.cur is not None and rec.pending is not None:
                total = float(tensor.detach())
                rec.cur["epochs"].append(dict(total=total, squared_error=total - sum(rec.pending.values()),
                                              **rec.pending))
                rec.pending = None
            return rec._backward(tensor, *a, **k)

        def mae(pred, y):
            out = rec._mae(pred, y)
            if rec.cur is not None and rec.cur["epochs"]:
                rec.cur["epochs"][-1]["validation_mae"] = float(out)
            return out

        def shapley(net, d, ev, stats):
            phi, empty, full = rec._shapley(net, d, ev, stats)
            rec.efficiency = max(rec.efficiency, float(np.abs(phi.sum(1) + empty - full).max()))
            with torch.no_grad():
                p = net.forward_all(*ph.tensors(d, ev, stats, d["y"])[:7]).numpy()
            rec.masking = max(rec.masking, float(np.abs(full - p).max()))
            return phi, empty, full

        arch.fit, m.masked_mae, torch.Tensor.backward, ph.shapley = fit, mae, backward, shapley
        arch.ArchNet.penalty = recorded_penalty
        return self

    def __exit__(self, *exc):
        ns = self.ns
        ns.arch.fit, ns.m.masked_mae, ns.torch.Tensor.backward, ns.ph.shapley = (self._fit, self._mae, self._backward,
                                                                                 self._shapley)
        del ns.arch.ArchNet.penalty
        return False


def write_csv(path: Path, rows: list) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def targets_in_window(ns, d, year) -> bool:
    """Every scored target of fold `year` lies inside the v05 test window and inside `year`."""
    _, y_ev = ns.sz.labels(d, year)
    for k, (_, o) in enumerate(d["keys"]):
        for j, h in enumerate(ns.m.H):
            if not np.isnan(y_ev[k, j]) and not (4 * year <= o + h < 4 * year + 4 and o + h < ns.m.CUTOFF):
                return False
    return True


def loss_rows(year, rec) -> list:
    return [dict(fold=year, source=f["source"], arm=f["arm"], seed=f["seed"], phase=f["phase"],
                 start="data" if f["init"] else "zero", epoch=e + 1, **ep) for f in rec.fits for e, ep in enumerate(f["epochs"])]


def git_state() -> dict:
    """Commit and dirty paths of the target repository and of the workspace that holds datasets/mixed-panel."""
    out = {}
    for name, where, paths in (("target", Path(__file__).resolve().parents[2], ["src", "tests"]),
                               ("workspace", ROOT, ["datasets/mixed-panel"])):
        git = lambda *a: subprocess.run(["git", "-C", str(where), *a], capture_output=True, text=True).stdout.strip()
        out[name] = dict(commit=git("rev-parse", "HEAD"),
                         dirty=[l for l in git("status", "--porcelain", "--", *paths).splitlines() if l.strip()])
    return out


def unrounded(ns, d, year, nets, keys) -> dict:
    """Unrounded seed forecasts of every refit network on the fold's evaluation cells, in eval mode (level scale)."""
    s = ns.final.setup(d, year)
    b = ns.ph.tensors(d, s["ev"], s["stats"], d["y"])
    out = {}
    for (seed, start, arm, net), key in zip(nets, keys):
        net.eval()
        with ns.torch.no_grad():
            out[key] = net.forward_all(*b[:7]).numpy().astype(np.float64) + d["base"][s["ev"]][:, None]
    out["__y__"] = s["y_ev"][s["ev"]] + d["base"][s["ev"]][:, None]
    out["__keys__"] = np.array([f"{d['keys'][k][0]}|{d['keys'][k][1]}" for k in s["ev"]])
    return out


def net_keys(nets, source) -> list:
    keys, seen = [], set()
    for seed, start, arm, _ in nets:
        k = f"{source}|{arm}|{start}|{seed}"
        if k in seen:                                   # the 2020-21 exclusion arm of folds 2021 and 2022
            k += "|exclude 2020-21"
        seen.add(k)
        keys.append(k)
    return keys


def check_rounding(pred_file: Path, preds: dict, model_of) -> int:
    """Stored (4-decimal) predictions equal the unrounded ones rounded; returns the number of cells checked."""
    keys = list(preds["__keys__"])
    index = {k: i for i, k in enumerate(keys)}
    n = 0
    for r in csv.DictReader(open(pred_file)):
        key = model_of(r)
        if key is None or key not in preds:
            continue
        v = preds[key][index[f"{r['country']}|{r['origin']}"], int(r["h"]) - 1]
        assert abs(round(float(v), 4) - float(r["pred"])) <= 1.0001e-4, (key, r, v)
        n += 1
    return n


def run_fold(ns, year: int, out: Path) -> dict:
    """One fold: the hybrid with both starts (final.evaluate, unchanged), the comparators and the architecture
    factorial arms (arch.evaluate, unchanged), recorded with per-seed checkpoints and unrounded forecasts."""
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    d = ns.sz.prepare()
    assert all(o + h < ns.m.CUTOFF or np.isnan(d["y"][i, j]) for i, (_, o) in enumerate(d["keys"])
               for j, h in enumerate(ns.m.H)), "a target at or after the cutoff was built"
    assert targets_in_window(ns, d, year) or year < FOLDS[0]
    with Recorder(ns, "hybrid") as rec:
        rows_ph, rows, sh, prof, info = ns.final.evaluate(d, year)
    t1 = time.time()
    ns.final.write_csv(out / "rows.csv", rows_ph)
    ns.final.write_csv(out / "predictions.csv", rows)
    np.savez_compressed(out / "shapley.npz", groups=np.array(ns.ph.NAMES), horizons=np.array(ns.m.H), **sh)
    np.savez_compressed(out / "profiles.npz", countries=np.array(list(ns.m.COUNTRY)), **prof)
    panel = ns.m.load()
    dm = ns.m.samples(panel, ns.m.RATES + ns.m.STRUCTURE + ns.m.FLOWS)
    comp = ns.m.evaluate(panel, dm, year, encoders=())          # baselines and ridges, no exploratory networks
    arms, ns.sz.ARMS = ns.sz.ARMS, ()
    try:
        comp += ns.sz.evaluate(d, year)                          # the two pooled ridges of the seasonal script
    finally:
        ns.sz.ARMS = arms
    comp += ns.lstnet.evaluate(d, year)
    write_csv(out / "comparators.csv", comp)
    t2 = time.time()
    with Recorder(ns, "factorial") as fac:
        fac_rows = ns.arch.evaluate(d, year)                     # the four architecture factorial arms (no claim)
    write_csv(out / "factorial.csv", fac_rows)
    t3 = time.time()
    write_csv(out / "losses.csv", loss_rows(year, rec) + loss_rows(year, fac))
    hk, fk = net_keys(rec.nets, "hybrid"), net_keys(fac.nets, "factorial")
    preds = unrounded(ns, d, year, rec.nets + fac.nets, hk + fk)
    np.savez_compressed(out / "unrounded.npz", **preds)
    ns.torch.save({k: {n: v.detach().clone() for n, v in net.state_dict().items()}
                   for k, (_, _, _, net) in zip(hk + fk, rec.nets + fac.nets)}, out / "checkpoints.pt")
    start_of = {"final": "data", "zero start": "zero"}
    checked = check_rounding(out / "predictions.csv", preds,
                             lambda r: f"hybrid|{ns.final.ARM}|{start_of[r['model']]}|{r['seed']}"
                             if r["model"] in start_of else None)
    checked += check_rounding(out / "factorial.csv", preds, lambda r: f"factorial|{r['model']}|data|{r['seed']}")
    meta = dict(fold=year, cutoff=ns.m.CUTOFF, arm=ns.final.ARM, passes=ns.final.PASSES, season_init=ns.final.INIT,
                seeds=list(ns.m.SEEDS), kappa2=info["kappa2"], efficiency_max_residual=rec.efficiency,
                masking_max_residual=rec.masking, unrounded_cells_checked=checked,
                seconds_hybrid=round(t1 - t0, 1), seconds_comparators=round(t2 - t1, 1), seconds_factorial=round(t3 - t2, 1),
                code={p.name: sha256(p) for p in sorted(PIPELINE.glob("*.py"))}, git=git_state(),
                module=sha256(Path(__file__)), finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    (out / "run.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def fold_worker(year: int, out: str) -> dict:
    """One held-out fold in its own process (spawned), so folds can run in parallel."""
    return run_fold(pipeline(WINDOW[1]), year, Path(out))


# ---------------------------------------------------------------- replay, probe, run

def replay(out: Path) -> dict:
    """Development fold 2022 under the v05 cutoff, compared with the development results (behaviour check)."""
    ns = pipeline(WINDOW[1])
    meta = run_fold(ns, 2022, out)
    dev = PIPELINE / "Results"
    same = {}
    same["rows.csv"] = (out / "rows.csv").read_bytes() == (dev / "final/2022/rows.csv").read_bytes()
    mine = {(r["model"], r["seed"], r["country"], r["origin"], r["h"]): r["pred"] for r in csv.DictReader(open(out / "predictions.csv"))}
    theirs = {(r["model"], r["seed"], r["country"], r["origin"], r["h"]): r["pred"]
              for r in csv.DictReader(open(dev / "final/2022/predictions.csv")) if r["model"] in ("final", "zero start")}
    same["predictions final and zero start"] = {k: v for k, v in mine.items() if k[0] in ("final", "zero start")} == theirs
    comp = {(r["model"], r["seed"], r["country"], r["origin"], r["h"]): r["pred"] for r in csv.DictReader(open(out / "comparators.csv"))}
    for name, folder in (("local linear, per country", "rolling"), ("pooled ridge", "seasonal"),
                         ("pooled ridge + country seasonal effects", "seasonal"), ("LSTNet (pooled)", "lstnet"),
                         ("seasonal naive", "rolling"), ("persistence", "rolling"),
                         ("SARIMA regression, per country (h=1)", "rolling")):
        ref = {(r["model"], r["seed"], r["country"], r["origin"], r["h"]): r["pred"]
               for r in csv.DictReader(open(dev / folder / "2022/predictions.csv")) if r["model"] == name}
        same[name] = {k: v for k, v in comp.items() if k[0] == name} == ref
    fac = {(r["model"], r["seed"], r["country"], r["origin"], r["h"]): r["pred"] for r in csv.DictReader(open(out / "factorial.csv"))}
    ref = {(r["model"], r["seed"], r["country"], r["origin"], r["h"]): r["pred"]
           for r in csv.DictReader(open(dev / "arch/2022/predictions.csv"))}
    same["architecture factorial arms"] = fac == ref
    a, b = np.load(out / "shapley.npz"), np.load(dev / "final/2022/shapley.npz")
    same["shapley"] = bool(np.allclose(a["phi"], b["phi"], atol=1e-9) and np.allclose(a["empty"], b["empty"], atol=1e-9))
    known = {name: KNOWN_REPLAY_DIFFERENCES[name] for name, ok in same.items() if not ok and name in KNOWN_REPLAY_DIFFERENCES}
    report = dict(fold=2022, identical=same, known_differences=known,
                  ok=all(ok or name in KNOWN_REPLAY_DIFFERENCES for name, ok in same.items()), run=meta)
    (out / "replay.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def probe() -> dict:
    """Timing probe on fold 2023 at the development cutoff: no target from 2023 is built, so nothing is scored.
    Times one seed of the hybrid (inner selection and refit) with each start, the extra cost the scored run adds
    being measured by the fold-2022 replay."""
    ns = pipeline(DEV_CUTOFF)
    d = ns.sz.prepare()
    s = ns.final.setup(d, 2023)
    assert not np.isfinite(s["y_ev"]).any(), "the probe built a 2023 target"
    t0 = time.time()
    ns.final.train(d, s, ns.m.SEEDS[0], init=True)
    t1 = time.time()
    ns.final.train(d, s, ns.m.SEEDS[0], init=False)
    t2 = time.time()
    replay_file = RESULTS / "replay" / "2022" / "replay.json"
    rep = json.loads(replay_file.read_text()) if replay_file.exists() else None
    out = dict(stage="full", device="cpu", threads=ns.torch.get_num_threads(), fold=2023, cutoff=DEV_CUTOFF,
               seconds_one_seed_data_start=round(t1 - t0, 1), seconds_one_seed_zero_start=round(t2 - t1, 1),
               training_samples=int(len(s["tr"])), scales=dict(folds=len(FOLDS), seeds=len(ns.m.SEEDS), starts=2,
                                                                 mc_dropout_passes=ns.final.PASSES))
    if rep:
        r = rep["run"]
        fold_s = r["seconds_hybrid"] + r["seconds_comparators"] + r.get("seconds_factorial", 0.)
        base = len(ns.final.setup(d, 2022)["tr"])                     # the replayed fold's training size
        growth = [(base + 112 * (k + 1)) / base for k in range(len(FOLDS))]   # 28 economies x 4 quarters a year
        out["replay_fold_2022_seconds"] = fold_s
        out["processes"] = len(FOLDS)
        out["cpu_count"] = os.cpu_count()
        out["estimate_minutes"] = dict(low=round(0.8 * fold_s * max(growth) / 60, 1),
                                       high=round(1.2 * fold_s * max(growth) / 60, 1),
                                       sequential_high=round(1.2 * fold_s * sum(growth) / 60, 1),
                                       method="fold-2022 replay seconds (hybrid, comparators, factorial arms) x training-size "
                                              "growth; one process per fold, wall time of the largest fold, +-20%")
        out["placement"] = "local" if out["estimate_minutes"]["high"] <= 20 else "cloud"
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "timing.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def run(authorization: str, fault: str | None = None, jobs: int = len(FOLDS)) -> dict:
    """The single held-out run of v05. Refuses when any held-out fold already exists, unless `fault` names the
    execution fault of a fold that did not finish: then only the unfinished folds are moved to runs/_failed/ and
    rerun, and the cause is recorded (v05: never after looking at a fold's errors)."""
    runs = RESULTS / "runs"
    finished = [y for y in FOLDS if (runs / str(y) / "run.json").exists()]
    started = [y for y in FOLDS if (runs / str(y)).exists()]
    manifest_file = RESULTS / "manifest.json"
    if fault is None and started:
        raise SystemExit("HELDOUT_ALREADY_RUN: the held-out folds are built once and scored once")
    if fault is not None and (not started or len(finished) == len(FOLDS)):
        raise SystemExit("HELDOUT_NO_FAULT: --fault reruns only folds of a started run that did not finish")
    code, inputs = check_model_code(), check_frozen_inputs()
    if not code["ok"] or not (inputs["ilostat_identical"] and inputs["flows_identical"] and inputs["panel_rebuilt_identical"]):
        raise SystemExit(f"HELDOUT_PRECONDITION: code {code['differ']}, inputs {inputs}")
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else dict(
        protocol="experiments-retrospective-unemployment-forecasting-and-selective-shapley-v05.md",
        proposal=__provenance__["revision"], authorization=authorization, folds=list(FOLDS),
        window=["2023Q1", "2025Q4"], raw_manifest_sha256=inputs["manifest_sha256"], model_code=code, inputs=inputs,
        git=git_state(), seeds=[801, 802, 803], started_utc=now, faults=[], runs={},
        notes=["France is not among the 28 economies, so the France 2024 Q1 break of v05 does not apply."])
    todo = [y for y in FOLDS if y not in finished]
    if fault is not None:
        for y in todo:
            if (runs / str(y)).exists():
                (runs / "_failed").mkdir(parents=True, exist_ok=True)
                shutil.move(str(runs / str(y)), str(runs / "_failed" / f"{y}-{now}"))
        manifest["faults"].append(dict(utc=now, cause=fault, authorization=authorization, rerun=todo))
    runs.mkdir(parents=True, exist_ok=True)
    manifest_file.write_text(json.dumps(manifest, indent=1) + "\n")
    if jobs > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(jobs, len(todo)), mp_context=multiprocessing.get_context("spawn")) as ex:
            metas = list(ex.map(fold_worker, todo, [str(runs / str(y)) for y in todo]))
    else:
        ns = pipeline(WINDOW[1])
        metas = [run_fold(ns, y, runs / str(y)) for y in todo]
    manifest["runs"].update({str(m_["fold"]): m_ for m_ in metas})
    manifest["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    manifest_file.write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


# ---------------------------------------------------------------- reports

def paired_module():
    if str(PIPELINE) not in sys.path:
        sys.path.insert(0, str(PIPELINE))
    import paired
    return paired


def fold_files(file: str) -> list:
    return [RESULTS / "runs" / str(y) / file for y in FOLDS if (RESULTS / "runs" / str(y) / file).exists()]


def forecasts(file: str, model: str) -> dict:
    """{(country, origin, h): (seed-mean forecast, outcome)} on the v05 test window (validation scheme: the
    seed-mean forecast is scored)."""
    p, y = defaultdict(list), {}
    for f in fold_files(file):
        for r in csv.DictReader(open(f)):
            if r["model"] != model or r["pred"] == "":
                continue
            k = (r["country"], int(r["origin"]), int(r["h"]))
            if WINDOW[0] <= k[1] + k[2] < WINDOW[1]:
                p[k].append(float(r["pred"]))
                y[k] = float(r["y"])
    return {k: (sum(v) / len(v), y[k]) for k, v in p.items()}


def errors(file: str, model: str, squared=False) -> dict:
    """Absolute (or squared) error of the seed-mean forecast per target cell."""
    return {k: (f - y) ** 2 if squared else abs(f - y) for k, (f, y) in forecasts(file, model).items()}


def seed_mean_forecasts(file: str, model: str) -> dict:
    return {k: f for k, (f, _) in forecasts(file, model).items()}


def boot_p(draws: list) -> float:
    """One-sided bootstrap p-value of H0: mean difference >= 0 (share of draws at or above zero)."""
    return (sum(x >= 0 for x in draws) + 1) / (len(draws) + 1)


def cluster_t(cells) -> tuple:
    """Informative panel test with economies as clusters, after Qu, Timmermann and Zhu (2024): a t statistic on
    the economy means of the loss differential with G - 1 degrees of freedom (one-sided, H0: mean >= 0). No
    verdict depends on it."""
    from scipy.stats import t as student
    by = defaultdict(list)
    for (c, _), v in cells:
        by[c].append(v)
    means = np.array([np.mean(v) for v in by.values()])
    g = len(means)
    stat = float(means.mean() / (means.std(ddof=1) / math.sqrt(g)))
    return stat, float(student.cdf(stat, g - 1)), g


def block_upper(cells, h, seed=0, draws=2000) -> float:
    """Informative moving-block bootstrap over target quarters (Kunsch 1989), block length = horizon."""
    import random
    by = defaultdict(list)
    for (c, o), v in cells:
        by[o + h].append(v)
    qs = sorted(by)
    b = max(h, 1)
    starts = list(range(len(qs) - b + 1))
    rng = random.Random(seed)
    out = []
    for _ in range(draws):
        pick = []
        while len(pick) < len(qs):
            s = rng.choice(starts)
            pick += qs[s:s + b]
        pick = pick[:len(qs)]
        vals = [v for q in pick for v in by[q]]
        out.append(sum(vals) / len(vals))
    out.sort()
    return out[int(0.95 * draws) - 1]


def contrast(paired, a: dict, b: dict, h: int, only=None) -> dict:
    cells = [((c, o), a[(c, o, hh)] - b[(c, o, hh)]) for (c, o, hh) in a
             if hh == h and (c, o, hh) in b and (only is None or c in only)]
    q, e = paired.draws(cells, lambda k: k[1] + h), paired.draws(cells, lambda k: k[0])
    mean = sum(v for _, v in cells) / len(cells)
    ma, mb = (np.mean([a[(c, o, h)] for (c, o), _ in cells]), np.mean([b[(c, o, h)] for (c, o), _ in cells]))
    return dict(n=len(cells), mean=mean, quarter_upper=q[1899], economy_upper=e[1899], quarter_two_sided=(q[50], q[1949]),
                economy_two_sided=(e[50], e[1949]), quarter_p=boot_p(q), economy_p=boot_p(e), mae_ratio=float(ma / mb),
                cells=cells, economies=len({c for (c, _), _ in cells}), quarters=len({o + h for (_, o), _ in cells}))


def sig_rows(name, hyp, exp, r, correction="none (intersection-union)", row=None) -> list:
    out = []
    for unit in ("quarter", "economy"):
        out.append(dict(comparison=f"{name}-{unit}", test=f"paired bootstrap over {'target quarters' if unit == 'quarter' else 'economies'}, "
                        "2,000 draws, seed 0, one-sided upper 95% bound (Ec. 11)", statistic=round(r["mean"], 4),
                        p_value=round(r[f"{unit}_p"], 4), p_adjusted=round(r[f"{unit}_p"], 4), correction=correction,
                        effect_size=round(r["mean"], 4), effect_size_name="mean paired absolute-error difference (pp)",
                        ci_low=None, ci_high=round(r[f"{unit}_upper"], 4), n=r["n"], alpha=ALPHA, hypothesis=hyp,
                        experiment=exp, mae_ratio=round(r["mae_ratio"], 4), protocol_row=row or name,
                        resampled_unit="target quarter" if unit == "quarter" else "economy",
                        quarters=r["quarters"], economies=r["economies"]))
    return out


def two_sided_rows(name, exp, r) -> list:
    """No-claim contrasts of v05 E10: two-sided 95% intervals of both bootstraps."""
    out = []
    for unit in ("quarter", "economy"):
        lo, hi = r[f"{unit}_two_sided"]
        out.append(dict(comparison=f"{name}-{unit}", test=f"paired bootstrap over {'target quarters' if unit == 'quarter' else 'economies'}, "
                        "2,000 draws, seed 0, two-sided 95% interval (no claim)", statistic=round(r["mean"], 4),
                        p_value=None, p_adjusted=None, correction="none (no claim)", effect_size=round(r["mean"], 4),
                        effect_size_name="mean paired absolute-error difference (pp)", ci_low=round(lo, 4),
                        ci_high=round(hi, 4), n=r["n"], alpha=ALPHA, hypothesis=None, experiment=exp,
                        resampled_unit="target quarter" if unit == "quarter" else "economy",
                        quarters=r["quarters"], economies=r["economies"]))
    return out


def verdict_h8(rs: list, finished: bool) -> str:
    """v05 order: supported, not supported, partially supported, inconclusive (which also takes an unfinished fold)."""
    if all(r["quarter_upper"] < 0 and r["economy_upper"] < 0 for r in rs) and finished:
        return "supported"
    if any(r["mean"] >= 0 for r in rs):
        return "not_supported"
    if all(r["quarter_upper"] < 0 or r["economy_upper"] < 0 for r in rs) and finished:
        return "partially_supported"
    return "inconclusive"


def mase_scales() -> dict:
    """Per economy: mean absolute seasonal difference (lag 4) of une15 before 2023 (Hyndman and Koehler 2006)."""
    by = defaultdict(dict)
    for r in csv.DictReader(open(PIPELINE / "panel.csv")):
        if r["une15"] != "" and int(r["quarter"]) < DEV_CUTOFF:
            by[r["country"]][int(r["quarter"])] = float(r["une15"])
    return {c: float(np.mean([abs(v[q] - v[q - 4]) for q in v if q - 4 in v])) for c, v in by.items()}


def fmt(x, d=3):
    return "" if x is None else (f"{x:+.{d}f}" if isinstance(x, float) else str(x))


def table(head, rows) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] +
                     ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def e10(paired) -> tuple:
    hyb = errors("predictions.csv", "final")
    finished = all((RESULTS / "runs" / str(y) / "run.json").exists() for y in FOLDS)
    res, sig, lines = {}, [], []
    for name, label, file, model, h in CONTRASTS:
        r = contrast(paired, hyb, errors(file, model), h)
        r["panel_t"], r["panel_p"], _ = cluster_t(r["cells"])
        r["block_upper"] = block_upper(r["cells"], h)
        res[name] = r
        sig += sig_rows(name, "H8", "E10", r)
        lines.append([label, fmt(r["mean"]), fmt(r["quarter_upper"]), fmt(r["economy_upper"]),
                      f"t = {r['panel_t']:+.2f} (p = {r['panel_p']:.3f}, {r['economies']} economies)", fmt(r["block_upper"]),
                      "below zero under both" if r["quarter_upper"] < 0 and r["economy_upper"] < 0 else "not below zero under both"])
    verdict = verdict_h8(list(res.values()), finished)
    md = "### E10. Confirmatory contrasts, hybrid minus comparator (pp), folds 2023-2025 (seed-mean forecasts)\n\n" + table(
        ["Contrast", "Mean difference", "Quarter bootstrap upper bound", "Economy bootstrap upper bound", "Panel test statistic",
         "Block bootstrap upper bound", "Reading"], lines) + f"\nVerdict (v05 order): **{verdict}**.\n\n"
    second, lines2 = [], []
    for name, label, file, model, h in SECONDARY:
        r = contrast(paired, hyb, errors(file, model), h)
        second += two_sided_rows(name, "E10", r)
        res[name] = r
        lines2.append([label, fmt(r["mean"]), "[{:+.3f}, {:+.3f}]".format(*r["quarter_two_sided"]),
                       "[{:+.3f}, {:+.3f}]".format(*r["economy_two_sided"]), r["n"]])
    md += "### E10. Contrasts without a claim, hybrid minus comparator (pp), two-sided 95% intervals\n\n" + table(
        ["Contrast", "Mean difference", "Quarter bootstrap interval", "Economy bootstrap interval", "Cells"], lines2) + "\n"
    scales, perf = mase_scales(), []
    for label, file, model in FORECASTERS:
        ae, se = errors(file, model), errors(file, model, squared=True)
        row = [label]
        for h in (1, 2, 3, 4):
            v = [x for k, x in ae.items() if k[2] == h]
            row.append(f"{np.mean(v):.3f}" if v else "")
        for h in (1, 4):
            v = [x for k, x in se.items() if k[2] == h]
            row.append(f"{math.sqrt(np.mean(v)):.3f}" if v else "")
        for h in (1, 4):
            v = [x / scales[k[0]] for k, x in ae.items() if k[2] == h]
            row.append(f"{np.mean(v):.3f}" if v else "")
        perf.append(row)
    md += "### E10. Forecasters on the held-out targets (own cells, seed-mean forecasts)\n\n" + table(
        ["Forecaster", "MAE h1", "MAE h2", "MAE h3", "MAE h4", "RMSE h1", "RMSE h4", "MASE h1", "MASE h4"], perf)
    return md, sig, res, verdict, second


def finished_folds() -> bool:
    return all((RESULTS / "runs" / str(y) / "run.json").exists() for y in FOLDS)


def e11() -> tuple:
    if str(PIPELINE) not in sys.path:
        sys.path.insert(0, str(PIPELINE))
    import uncertainty as u
    rows = u.load_rows(str(dev_results() / "final"), str(RESULTS / "runs"))
    pairs = u.intervals(rows, FOLDS)["conformal, by horizon and group"]
    pairs = [(r, iv) for r, iv in pairs if r["fold"] in FOLDS]
    res, lines, sig = {}, [], []
    for g in GROUPS:
        p = [x for x in pairs if x[0]["group"] == g]
        cov, width, _ = u.score(p)
        byh = [u.score([x for x in p if x[0]["h"] == h])[0] for h in (1, 2, 3, 4)]
        inside = .85 <= cov <= .95
        res[g] = dict(n=len(p), coverage=cov, width=width, by_h=byh, inside=inside)
        lines.append([g, len(p), f"{cov:.3f}", f"{width:.3f}"] + [f"{c:.3f}" for c in byh] + ["inside" if inside else "outside"])
        sig.append(dict(comparison=f"E11-H13-coverage-{g.lower().replace(' ', '-')}", test="deterministic coverage range check [0.85, 0.95]",
                        statistic=round(cov, 4), p_value=None, p_adjusted=None, correction="none (deterministic)",
                        effect_size=round(cov, 4), effect_size_name="coverage of the 90% interval", ci_low=0.85, ci_high=0.95,
                        n=len(p), alpha=ALPHA, hypothesis="H13", experiment="E11"))
    n_in = sum(v["inside"] for v in res.values())
    verdict = ("supported" if n_in == 4 else "partially_supported" if n_in == 3 else "not_supported") \
        if finished_folds() else "inconclusive"
    md = "### E11. Conformal coverage by group, held-out folds 2023-2025 (calibration: every earlier fold, pandemic included)\n\n" + table(
        ["Group", "Outcomes", "Coverage", "Mean width", "Coverage h1", "Coverage h2", "Coverage h3", "Coverage h4", "Range"], lines)
    md += f"\nVerdict: **{verdict}** ({n_in} of 4 groups inside [0.85, 0.95]).\n\n"
    return md, sig, res, verdict, {(r["country"], int(r["origin"]), r["h"]): iv for r, iv in pairs}


def seed_pair_min(prof, key) -> tuple:
    P = [prof[f"{key}|{s}"].ravel() for s in (801, 802, 803)]
    pairs = {(a, b): float(np.corrcoef(P[i], P[j])[0, 1]) for i, a in enumerate((801, 802, 803))
             for j, b in enumerate((801, 802, 803)) if i < j}
    return min(pairs.values()), pairs


def e12(paired) -> tuple:
    lines, mins = [], {}
    for y in FOLDS:
        prof = np.load(RESULTS / "runs" / str(y) / "profiles.npz")
        mins[y] = (seed_pair_min(prof, "final")[0], seed_pair_min(prof, "zero start")[0])
        lines.append([y, f"{mins[y][0]:.3f}", f"{mins[y][1]:.3f}"])
    r = contrast(paired, errors("predictions.csv", "final"), errors("predictions.csv", "zero start"), 1, only=FIVE)
    dev = dev_results()
    p20 = np.load(dev / "final/2020/profiles.npz")
    mean = lambda p: np.mean([p[f"final|{s}"] for s in (801, 802, 803)], 0).ravel()
    readings = {}
    for reading, folder, label in (("through-2022", "final-profile2022", "trained through 2022"),
                                   ("fold-2022", "final/2022", "fold 2022, trained through 2021")):
        p22 = np.load(dev / folder / "profiles.npz")
        r12 = {f"fold 2020 (through 2019) against {label} (seed means)": float(np.corrcoef(mean(p20), mean(p22))[0, 1])}
        r12.update({f"{label}, seeds {a} and {b}": v for (a, b), v in seed_pair_min(p22, "final")[1].items()})
        readings[reading] = r12
    h12 = readings[DECISIONS["h12_model"]] if DECISIONS["h12_model"] else {k: v for r12 in readings.values() for k, v in r12.items()}
    beside = {k: v for name, r12 in readings.items() if name != DECISIONS["h12_model"] for k, v in r12.items()}
    h9_corr = all(v[0] >= .9 for v in mins.values())
    both = r["quarter_upper"] < 0 and r["economy_upper"] < 0
    one = r["quarter_upper"] < 0 or r["economy_upper"] < 0
    if both and h9_corr and finished_folds():
        v9 = "supported"
    elif not h9_corr or r["mean"] >= 0:
        v9 = "not_supported"
    elif one and finished_folds():
        v9 = "partially_supported"
    else:
        v9 = "inconclusive"
    v12 = ("supported" if all(v >= .9 for v in h12.values()) else "not_supported") if DECISIONS["h12_model"] \
        else "owed: operator decision on the H12 model (v05 hypothesis vs protocol paragraph)"
    md = "### E12. Lowest seed-pair correlation of the 28 x 4 seasonal profiles, held-out folds\n\n" + table(
        ["Fold", "Data start", "Zero start"], lines)
    md += "\n### E12. H9 contrast at h1, data start minus zero start (FIN, COL, TUR, PER, SRB)\n\n" + table(
        ["Contrast", "Mean difference h1", "Quarter bootstrap upper bound", "Economy bootstrap upper bound", "n"],
        [["Data start - zero start", fmt(r["mean"]), fmt(r["quarter_upper"]), fmt(r["economy_upper"]), r["n"]]])
    md += "\n### E12. H12 profile agreement (development runs)\n\n" + table(["Profile agreement", "Correlation"],
                                                                         [[k, f"{v:.3f}"] for k, v in h12.items()] +
                                                                         [[k + " (other reading, not judged)", f"{v:.3f}"]
                                                                          for k, v in beside.items()])
    md += f"\nVerdicts: H9 **{v9}**, H12 **{v12}**.\n\n"
    sig = sig_rows("E12-H9-data-minus-zero-start-h1", "H9", "E12", r, correction="none (single contrast)")
    return md, sig, dict(mins=mins, contrast={k: v for k, v in r.items() if k != "cells"}, h12=h12,
                         h12_readings=readings, h12_model=DECISIONS["h12_model"]), (v9, v12)


CHILD = r'''
import json, os, sys, numpy as np
sys.path.insert(0, os.getcwd())
import explain3 as e3, checks as c, dissipation as dz
out = {"planes": {}, "h11": {}, "h14": {}}
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    e3.main()
    rng = np.random.default_rng(0)
    c.c4(rng)
    c.c5(rng)
out["text"] = buf.getvalue()
for name, pair in e3.PLANES.items():
    Z, DZ, own, std = e3.plane(pair, until=2023 * 4)
    A, w, d = e3.fit(Z, DZ)
    out["planes"][name] = dict(A=A.tolist(), Z=Z.tolist(), DZ=DZ.tolist(), own=own.tolist())
import csv, glob
rows = [r for y in json.loads(sys.argv[4]) for r in csv.DictReader(open(f"{sys.argv[1]}/{y}/rows.csv"))
        if r["group"] == "Europe"]                       # v05 H11: European economies
e3.rng = np.random.default_rng(0)
res = {}
with contextlib.redirect_stdout(buf):
    e3.cycle_table(rows, res)
out["h11"] = {f"{k[0]}|{k[1]}": {kk: vv for kk, vv in v.items() if kk != "records"} for k, v in res.items()}
recs = dz.records(sys.argv[2])
for key, x, y, within in (("relaxation-between-h1", "gap", "share1", False), ("circulation-within-h1", "aff", "share1", True)):
    vals = dz.draws(recs, x, y, within)
    out["h14"][key] = dict(rho=float(dz.rho(recs, x, y, within)), lo=float(np.percentile(vals, 2.5)),
                           hi=float(np.percentile(vals, 97.5)), draws=[float(v) for v in vals],
                           countries=len({r["c"] for r in recs}), n=len(recs))
json.dump(out, open(sys.argv[3], "w"))
'''


def child_lenses() -> dict:
    """E13 planes through 2022 and E15 lenses in a separate interpreter at the development cutoff, reading the
    v05 Eurostat snapshot (the planes and H14 use data through 2022 only; H11 refits planes before each held-out
    year)."""
    with tempfile.TemporaryDirectory() as tmp:
        script, out = Path(tmp) / "child.py", Path(tmp) / "out.json"
        script.write_text(CHILD)
        env = dict(os.environ, MIXED_PANEL_EUROSTAT_RAW=str(RAW / "eurostat"))
        subprocess.run([sys.executable, str(script), str(RESULTS / "runs"), str(dev_results() / "final"), str(out),
                        json.dumps(list(FOLDS))],
                       cwd=PIPELINE, env=env, check=True)
        return json.loads(out.read_text())


def md_rows(text, start):
    return [[c.strip() for c in line.strip().strip("|").split("|")] for line in text.splitlines() if line.startswith("| " + start)]


def interval(text):
    import re
    lo, hi = re.search(r"\[([+-]?\d+\.\d+), ([+-]?\d+\.\d+)\]", text).groups()
    return float(lo), float(hi)


def e13(lens) -> tuple:
    text, lines, sig, verdicts = lens["text"], [], [], {}
    for name in lens["planes"]:
        top = md_rows(text, name)
        main = next(r for r in top if len(r) == 9)
        c4 = [r for r in top if len(r) == 11]
        cs, share = int(main[1]), main[6]
        same, total = (int(x) for x in share.split("/"))
        lo, hi = interval(main[4])
        ma = next(r for r in c4 if r[1] == "moving average")
        A = np.array(lens["planes"][name]["A"])
        ev = np.linalg.eigvals(A)
        complex_stable = abs(ev[0].imag) > 1e-9 and ev[0].real < 0
        meets = complex_stable and same >= 2 * total / 3 and (lo > 0 or hi < 0)
        verdicts[name] = "inconclusive" if cs < 10 else ("meets" if meets else "fails")
        for r in c4:
            lines.append([name, r[1], r[4], f"{same}/{total}" if r[1] == "moving average" else r[10],
                          f"[{lo:+.3f}, {hi:+.3f}]" if r[1] == "moving average" else "", r[8],
                          verdicts[name] if r[1] == "moving average" else "robustness, not judged"])
        slug = name.split(" (")[0].lower().replace(" ", "-")
        sig.append(dict(comparison=f"E13-H10-decay-{slug}", test="country bootstrap of the pooled decay, 500 draws (Ec. 8)",
                        statistic=float(main[4].split()[0]), p_value=None, p_adjusted=None, correction="none (per-plane criterion)",
                        effect_size=float(main[4].split()[0]), effect_size_name="decay (symmetric part R)", ci_low=lo, ci_high=hi,
                        n=cs, alpha=ALPHA, hypothesis="H10", experiment="E13", psd_share=float(ma[8]),
                        eigenvalues=ma[4], rotation_share=f"{same}/{total}"))
    verdict = e13_verdict(verdicts, DECISIONS["e13_combination"])
    other = e13_verdict(verdicts, "per-plane" if DECISIONS["e13_combination"] == "literal" else "literal")
    md = "### E13. Phase planes through 2022 on the v05 snapshot (moving average judged; two treatments for robustness)\n\n" + table(
        ["Plane", "Treatment", "Eigenvalues of A", "Rotation share", "Decay interval", "PSD share of R", "Reading"], lines)
    c5 = [l for l in text.split("## C5.")[1].splitlines() if l.startswith("|")] if "## C5." in text else []
    md += "\n### E13. Slutsky-Yule surrogates (500 draws)\n\n" + "\n".join(c5) + "\n"
    md += f"\nVerdict ({DECISIONS['e13_combination']} combination, operator 2026-12-18): **{verdict}** (per plane: " + \
        ", ".join(f"{k.split(' (')[0]} {v}" for k, v in verdicts.items()) + f"; the other combination reads {other}).\n\n"
    return md, sig, verdicts, verdict


def e13_verdict(planes: dict, rule) -> str:
    """H10 over the four planes. v05 lists the outcomes without ordering the under-ten rule against the others."""
    if rule is None:
        readings = {r: e13_verdict(planes, r) for r in ("literal", "per-plane")}
        return "owed: operator decision on the E13 combination rule (" + ", ".join(f"{k}: {v}" for k, v in readings.items()) + ")"
    if rule == "literal" and "inconclusive" in planes.values():
        return "inconclusive"
    met = sum(v == "meets" for v in planes.values())
    return "supported" if met == len(planes) else "partially_supported" if met else "not_supported"


def bh(ps: dict) -> dict:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m, out, prev = len(items), {}, 1.0
    for i in range(m - 1, -1, -1):
        k, p = items[i]
        prev = min(prev, p * m / (i + 1))
        out[k] = prev
    return out


def two_sided(draws) -> float:
    """Two-sided bootstrap p-value of a zero correlation: twice the smaller tail share, each tail counted with the
    usual +1 correction, (k + 1) / (B + 1)."""
    d = np.array(draws)
    return float(min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (len(d) + 1)))


def e15(lens) -> tuple:
    rows, ps, stats = [], {}, {}
    for plane in ("Beveridge (u, vacancies)", "Goodwin (employment rate, wage share)"):
        r = lens["h11"].get(f"{plane}|4")
        if r is None:
            continue
        key = f"E15-H11-{plane.split(' (')[0].lower()}-h4"
        stats[key] = (r["rho"], r["lo"], r["hi"], r["countries"], "H11")
        ps[key] = two_sided(r["draws"])
    for k, r in lens["h14"].items():
        key = f"E15-H14-{k}"
        stats[key] = (r["rho"], r["lo"], r["hi"], r["countries"], "H14")
        ps[key] = two_sided(r["draws"])
    adj = bh(ps)
    sig = []
    for key, (rho, lo, hi, n, hyp) in stats.items():
        rows.append([key, f"{rho:+.2f}", f"[{lo:+.2f}, {hi:+.2f}]", n, f"{ps[key]:.3f}", f"{adj[key]:.3f}"])
        sig.append(dict(comparison=key, test="Spearman correlation, country bootstrap (2,000 draws for H14, 300 for H11)",
                        statistic=round(rho, 4), p_value=round(ps[key], 4), p_adjusted=round(adj[key], 4),
                        correction="Benjamini-Hochberg (exploratory)", effect_size=round(rho, 4),
                        effect_size_name="Spearman correlation", ci_low=round(lo, 4), ci_high=round(hi, 4), n=n, alpha=ALPHA,
                        hypothesis=hyp, experiment="E15"))
    def judge(lo, hi, sign):
        if lo > 0 or hi < 0:
            return "supported" if (lo > 0) == (sign > 0) else "not_supported"
        return "inconclusive"
    v11 = {k.split("-")[2]: judge(stats[k][1], stats[k][2], +1) for k in stats if stats[k][4] == "H11"}   # one per plane
    h14 = [judge(stats[k][1], stats[k][2], -1) for k in stats if stats[k][4] == "H14"]
    v14 = "supported" if all(v == "supported" for v in h14) else ("partially_supported" if "supported" in h14 else
                                                                  "not_supported" if "not_supported" in h14 else "inconclusive")
    md = "### E15. Exploratory lenses (H11 on the held-out folds at h4, H14 on development data through 2022)\n\n" + table(
        ["Comparison", "Spearman", "95% country bootstrap", "Economies", "Raw p", "BH-adjusted p"], rows)
    md += ("\nIntervals are unadjusted 95% country-bootstrap intervals; the Benjamini-Hochberg adjustment applies to the "
           "p-values beside them.\n")
    md += "\nVerdicts (exploratory): " + ", ".join(f"H11 {k} **{v}**" for k, v in v11.items()) + f", H14 **{v14}**.\n\n"
    return md, sig, stats, (v11, v14)


def attribution_shares(files) -> tuple:
    """Shares of absolute group Shapley value per input group and horizon, over the scored cells of `files`,
    for all economies and per group of economies (seed-mean attributions, as stored)."""
    names, by = None, {}
    for f in files:
        z = np.load(f)
        names = list(z["groups"]) if "groups" in z else list(paired_names())
        for i, key in enumerate(z["keys"]):
            c = str(key).split("|")[0]
            phi = np.nan_to_num(np.abs(z["phi"][i]) * ~np.isnan(z["y"][i])[None, :])
            for g in ("all", GROUP_OF[c]):
                by[g] = by.get(g, 0) + phi
    return names, {g: v / v.sum(0, keepdims=True) for g, v in by.items()}


def paired_names():
    if str(PIPELINE) not in sys.path:
        sys.path.insert(0, str(PIPELINE))
    import posthoc
    return posthoc.NAMES


def e14() -> tuple:
    names, shares = attribution_shares([RESULTS / "runs" / str(y) / "shapley.npz" for y in FOLDS])
    _, dev = attribution_shares(sorted((dev_results() / "final").glob("*/shapley.npz")))
    eff = max(json.loads((RESULTS / "runs" / str(y) / "run.json").read_text())["efficiency_max_residual"] for y in FOLDS)
    pct = lambda x: f"{100 * x:.0f}%"
    lines = [[n] + [pct(shares["all"][i, j]) for j in range(4)] + [pct(dev["all"][i, j]) for j in range(4)]
             for i, n in enumerate(names)]
    ok = eff <= EFFICIENCY_TOL
    if not ok:                                          # v05: a broken efficiency check stops the reading
        return (f"### E14. Exact group Shapley\n\nLargest efficiency residual {eff:.2e} pp exceeds {EFFICIENCY_TOL:g}: "
                "**broken**; the run is not supported as an implementation and no share is read.\n\n"), names, shares, eff, ok, dev
    md = "### E14. Share of absolute group Shapley value by horizon, held-out forecasts beside development folds 2012-2022\n\n" + table(
        ["Input group", "Held-out h1", "Held-out h2", "Held-out h3", "Held-out h4", "Development h1", "Development h2",
         "Development h3", "Development h4"], lines)
    lines = [[n] + [pct(shares[g][i, j]) for g in GROUPS for j in (0, 3)] for i, n in enumerate(names)]
    md += "\n### E14. Held-out shares by group of economies (h1 and h4)\n\n" + table(
        ["Input group"] + [f"{g} h{h}" for g in GROUPS for h in (1, 4)], lines)
    md += f"\nLargest efficiency residual over all forecasts and seeds: {eff:.2e} pp (tolerance {EFFICIENCY_TOL:g}): " \
          f"**{'holds' if ok else 'broken'}**.\n\n"
    return md, names, shares, eff, ok, dev


GROUP_OF: dict = {}


def load_groups():
    for r in csv.DictReader(open(PIPELINE / "panel.csv")):
        GROUP_OF[r["country"]] = r["group"]


def examples() -> dict:
    """One economy per group: the median fold-2022 seasonal amplitude in its group (lower median), data start."""
    prof = np.load(dev_results() / "final" / "2022" / "profiles.npz")
    cs = list(prof["countries"])
    P = np.mean([prof[f"final|{s}"] for s in (801, 802, 803)], 0)
    amp = {c: float(P[i].max() - P[i].min()) for i, c in enumerate(cs)}
    out = {}
    for g in GROUPS:
        members = sorted((c for c in cs if GROUP_OF[c] == g), key=lambda c: amp[c])
        out[g] = members[(len(members) - 1) // 2]
    return out


def report(planes: bool = True) -> dict:
    """E10-E15 from the run under RESULTS. `planes=False` leaves E13 out (its planes do not use the forecaster)."""
    load_groups()
    paired = paired_module()
    md10, sig10, res10, v10, second10 = e10(paired)
    md11, sig11, res11, v11, conformal = e11()
    md12, sig12, res12, v12 = e12(paired)
    lens = child_lenses()
    md13, sig13, res13, v13 = e13(lens) if planes else (None, [], {}, "not repeated")
    md14, names, shares, eff, eff_ok, dev_shares = e14()
    md15, sig15, res15, v15 = e15(lens)
    (RESULTS / "tables").mkdir(parents=True, exist_ok=True)
    for k, md in (("e10", md10), ("e11", md11), ("e12", md12), ("e13", md13), ("e14", md14), ("e15", md15)):
        if md is not None:
            (RESULTS / "tables" / f"{k}.md").write_text(md)
    if planes:
        (RESULTS / "tables" / "e13-planes-raw.md").write_text(lens["text"])
    sig14 = [dict(comparison="E14-efficiency", test="deterministic efficiency check, |sum of group values - (full - empty)| "
                  "per forecast, seed and horizon (Ec. 7)", statistic=float(eff), p_value=None, p_adjusted=None,
                  correction="none (deterministic)", effect_size=float(eff), effect_size_name="largest efficiency residual (pp)",
                  ci_low=None, ci_high=EFFICIENCY_TOL, n=None, alpha=None, hypothesis=None, experiment="E14")]
    sig12 += [dict(comparison=f"E12-H12-{i + 1}", test="deterministic correlation threshold 0.9", statistic=round(v, 4),
                   p_value=None, p_adjusted=None, correction="none (deterministic)", effect_size=round(v, 4),
                   effect_size_name=k, ci_low=0.9, ci_high=None, n=None, alpha=None, hypothesis="H12", experiment="E12")
              for i, (k, v) in enumerate(res12["h12"].items())]
    (RESULTS / "significance.json").write_text(json.dumps(sig10 + sig11 + sig12 + sig13 + sig14 + sig15, indent=1) + "\n")
    (RESULTS / "significance_no_claim.json").write_text(json.dumps(second10, indent=1) + "\n")
    summary = dict(stage="full", folds=list(FOLDS), window=["2023Q1", "2025Q4"],
                   verdicts=dict(E10_H8=v10, E11_H13=v11, E12_H9=v12[0], E12_H12=v12[1], E13_H10=v13, **{f'E15_H11_{k}': v for k, v in v15[0].items()},
                                 E15_H14=v15[1], E14_efficiency="holds" if eff_ok else "broken"),
                   e10={k: {kk: vv for kk, vv in v.items() if kk != "cells"} for k, v in res10.items()},
                   e11=res11, e12=res12, e13=res13, e14=dict(efficiency_max_residual=eff, development_shares_all={n: dev_shares['all'][i].round(4).tolist() for i, n in enumerate(names)},
                                                           shares_all={n: shares["all"][i].round(4).tolist() for i, n in enumerate(names)}),
                   e15={k: list(v) for k, v in res15.items()}, examples=EXAMPLES,
                   examples_recomputed_equal=examples() == EXAMPLES, decisions=DECISIONS)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    figures(lens, conformal, names, shares if eff_ok else None, EXAMPLES, planes)
    return summary["verdicts"]


# ---------------------------------------------------------------- figures and illustrative raw material

def figures(lens, conformal, names, shares, ex, planes: bool = True) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from Unemployment_Forecast_Benchmark.ps_figures import apply_style, forecast_plot, heatmap_plot, line_plot, save_figure
    fig_dir, ill = RESULTS / "figures", RESULTS / "illustrative"
    fig_dir.mkdir(parents=True, exist_ok=True)
    ill.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        save_figure(fig, fig_dir / f"{name}.pdf", png_preview=True)
        shutil.copyfile(fig_dir / f"{name}.png", ill / f"{name}.png")
        plt.close(fig)

    every = [r for y in FOLDS for r in csv.DictReader(open(RESULTS / "runs" / str(y) / "losses.csv"))]
    losses = [r for r in every if r.get("source", "hybrid") == "hybrid"]        # the figures read the hybrid's fits
    history = [dict(epoch=int(r["epoch"]), fold=int(r["fold"]), seed=int(r["seed"]),
                    model=(f"{r['phase']} {r['start']} start" if r.get("source", "hybrid") == "hybrid"
                           else f"{r['arm']} ({r['phase']})"),
                    loss=float(r["total"]), squared_error=float(r["squared_error"]), embedding=float(r["embedding"]),
                    seasonal_deviation=float(r["seasonal_deviation"]), group_pattern=float(r["group_pattern"]),
                    **({"val_mae": float(r["validation_mae"])} if r.get("validation_mae") else {})) for r in every]
    write_csv(RESULTS / "history.csv", history)
    terms = ("squared_error", "embedding", "seasonal_deviation", "group_pattern", "total")
    ref = [r for r in losses if r["fold"] == str(FOLDS[0]) and r["phase"] == "refit" and r["start"] == "data"]
    epochs = sorted({int(r["epoch"]) for r in ref})
    curves = {t: [float(np.mean([float(r[t]) for r in ref if int(r["epoch"]) == e])) for e in epochs] for t in terms}
    sds = {t: [float(np.std([float(r[t]) for r in ref if int(r["epoch"]) == e])) for e in epochs] for t in terms}
    zero = [t for t in terms if all(v == 0 for v in curves[t])]       # the country embedding never leaves zero
    shown = [t for t in terms if t not in zero]
    json.dump(dict(fold=FOLDS[0], phase="refit", start="data", epochs=epochs, mean_over_seeds=curves, sd_over_seeds=sds,
                   identically_zero=zero), open(ill / "e10-loss-terms.json", "w"))
    w, h = apply_style(10, 0.8)
    fig, ax = plt.subplots(figsize=(w, h))
    label = lambda t: "total" if t == "total" else t.replace("_", " ")
    line_plot(ax, epochs, {label(t): curves[t] for t in shown},
              bands={label(t): ([max(m_ - s_, 1e-12) for m_, s_ in zip(curves[t], sds[t])],
                                [m_ + s_ for m_, s_ in zip(curves[t], sds[t])]) for t in shown})
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss term, mean +- sd over seeds")
    save(fig, "e10-loss-terms")

    rows = [r for y in FOLDS for r in csv.DictReader(open(RESULTS / "runs" / str(y) / "rows.csv"))]
    parts = {g: {p: [float(np.mean([float(r[p]) for r in rows if r["country"] == c and r["h"] == str(h)])) for h in (1, 2, 3, 4)]
                 for p in ("skip", "deep", "seasonal")} for g, c in ex.items()}
    json.dump(dict(examples=ex, mean_components_by_horizon=parts), open(ill / "e10-decomposition.json", "w"))
    w, h = apply_style(10, 1.0, aspect=2.2)
    fig, axes = plt.subplots(1, 4, figsize=(w, h), sharey=True)
    for ax, (g, c) in zip(axes, ex.items()):
        pos, neg = np.zeros(4), np.zeros(4)                 # stacked: positive parts up, negative parts down
        for name, key in (("highway", "skip"), ("core", "deep"), ("seasonal", "seasonal")):
            v = np.array(parts[g][key])
            ax.bar(range(4), v, bottom=np.where(v >= 0, pos, neg), label=name, width=.7)
            pos, neg = pos + np.clip(v, 0, None), neg + np.clip(v, None, 0)
        ax.axhline(0, color="0.5", linewidth=.6)
        ax.set_xticks(range(4), ["h1", "h2", "h3", "h4"])
        ax.set_xlabel(f"{c} ({g})")
    axes[0].legend(frameon=False)
    axes[0].set_ylabel("Mean component (scaled units)")
    save(fig, "e10-decomposition")

    panel = defaultdict(dict)
    for r in csv.DictReader(open(PIPELINE / "panel.csv")):
        if r["une15"] != "":
            panel[r["country"]][int(r["quarter"])] = float(r["une15"])
    lst = seed_mean_forecasts("comparators.csv", "LSTNet (pooled)")
    rid = seed_mean_forecasts("comparators.csv", "pooled ridge + country seasonal effects")
    origin = 4 * FOLDS[0] - 1
    w, h = apply_style(10, 1.0, aspect=1.3)
    fig, axes = plt.subplots(2, 2, figsize=(w, h))
    raw = {}
    for ax, (g, c) in zip(axes.ravel(), ex.items()):
        mine = {int(r["h"]): r for r in rows if r["country"] == c and int(r["origin"]) == origin}
        hs = sorted(mine)
        t_in = [q / 4 for q in range(origin - 7, origin + 1)]
        t_out = [(origin + h_) / 4 for h_ in hs]
        preds = {"Hybrid": [float(mine[h_]["pred"]) for h_ in hs], "Pooled LSTNet": [lst[(c, origin, h_)] for h_ in hs],
                 "Ridge, country seasonal": [rid[(c, origin, h_)] for h_ in hs]}
        bands = {"Hybrid": ([conformal[(c, origin, h_)][0] for h_ in hs], [conformal[(c, origin, h_)][1] for h_ in hs])}
        mc = ([float(mine[h_]["mc_mean"]) - 1.645 * float(mine[h_]["mc_sd"]) for h_ in hs],
              [float(mine[h_]["mc_mean"]) + 1.645 * float(mine[h_]["mc_sd"]) for h_ in hs])
        preds["MC dropout mean"] = [float(mine[h_]["mc_mean"]) for h_ in hs]
        bands["MC dropout mean"] = mc
        forecast_plot(ax, t_in, [panel[c][q] for q in range(origin - 7, origin + 1)], t_out,
                      [float(mine[h_]["y"]) for h_ in hs], preds, bands=bands)
        ax.set_xlabel(f"{c} ({g}), year")
        ax.set_ylabel("Unemployment rate (%)")
        if ax is not axes[0, 0] and ax.get_legend():
            ax.get_legend().remove()
        raw[c] = dict(group=g, origin=origin, t_input=t_in, y_input=[panel[c][q] for q in range(origin - 7, origin + 1)],
                      t_output=t_out, target=[float(mine[h_]["y"]) for h_ in hs], predictions=preds,
                      bands={k: [list(v[0]), list(v[1])] for k, v in bands.items()},
                      band_methods={"Hybrid": "conformal by horizon and group (Ec. 10), 90%",
                                    "MC dropout mean": "Monte Carlo dropout, 50 passes x 3 seeds, mean +- 1.645 sd"})
    json.dump(raw, open(ill / "e10-examples.json", "w"))
    save(fig, "e10-examples")

    w, h = apply_style(10, 1.0, aspect=2.4)
    fig, axes = plt.subplots(1, 2, figsize=(w, h))
    for y in FOLDS:
        ref = [r for r in losses if r["fold"] == str(y) and r["phase"] == "refit" and r["start"] == "data"]
        ep = sorted({int(r["epoch"]) for r in ref})
        mu = [float(np.mean([float(r["total"]) for r in ref if int(r["epoch"]) == e])) for e in ep]
        sd = [float(np.std([float(r["total"]) for r in ref if int(r["epoch"]) == e])) for e in ep]
        line_plot(axes[0], ep, {str(y): mu}, bands={str(y): ([a - b for a, b in zip(mu, sd)], [a + b for a, b in zip(mu, sd)])})
        inn = [r for r in losses if r["fold"] == str(y) and r["phase"] == "inner" and r["start"] == "data" and r.get("validation_mae")]
        ep = sorted({int(r["epoch"]) for r in inn})
        mu = [float(np.mean([float(r["validation_mae"]) for r in inn if int(r["epoch"]) == e])) for e in ep]
        sd = [float(np.std([float(r["validation_mae"]) for r in inn if int(r["epoch"]) == e])) for e in ep]
        line_plot(axes[1], ep, {str(y): mu}, bands={str(y): ([a - b for a, b in zip(mu, sd)], [a + b for a, b in zip(mu, sd)])})
    axes[0].set_xlabel("Epoch (refit)")
    axes[0].set_ylabel("Training loss")
    axes[1].set_xlabel("Epoch (inner selection)")
    axes[1].set_ylabel("Inner-validation MAE")
    save(fig, "e10-convergence")

    dev = np.load(dev_results() / "final" / "2022" / "profiles.npz")
    last = np.load(RESULTS / "runs" / str(FOLDS[-1]) / "profiles.npz")
    cs = list(dev["countries"])
    order = sorted(range(len(cs)), key=lambda i: (GROUPS.index(GROUP_OF[cs[i]]), cs[i]))
    w, h = apply_style(10, 1.0, aspect=1.0)
    fig, axes = plt.subplots(1, 4, figsize=(w, h), sharey=True)
    mats = {}
    for ax, (label, prof, key) in zip(axes, (("2022 data", dev, "final"), ("2022 zero", dev, "zero start"),
                                              (f"{FOLDS[-1]} data", last, "final"), (f"{FOLDS[-1]} zero", last, "zero start"))):
        M = np.mean([prof[f"{key}|{s}"] for s in (801, 802, 803)], 0)[order]
        mats[label] = M.tolist()
        heatmap_plot(ax, M.tolist(), x_labels=["Q1", "Q2", "Q3", "Q4"], y_labels=[cs[i] for i in order] if ax is axes[0] else None,
                     colorbar=ax is axes[-1])
        ax.set_xlabel(label)
    json.dump(dict(rows=[cs[i] for i in order], profiles=mats), open(ill / "e12-profiles.json", "w"))
    save(fig, "e12-profiles")

    if planes:
        w, h = apply_style(10, 1.0, aspect=1.0)
        fig, axes = plt.subplots(2, 2, figsize=(w, h))
        for ax, (name, p) in zip(axes.ravel(), lens["planes"].items()):
            Z, DZ, A = np.array(p["Z"]), np.array(p["DZ"]), np.array(p["A"])
            g = np.linspace(-2.5, 2.5, 9)
            X, Y = np.meshgrid(g, g)
            U = A[0, 0] * X + A[0, 1] * Y
            V = A[1, 0] * X + A[1, 1] * Y
            ax.quiver(X, Y, U, V, color="0.6", angles="xy")
            own = np.array(p["own"])
            for c in sorted(set(own))[:8]:
                ax.plot(Z[own == c, 0], Z[own == c, 1], linewidth=0.6)
            ax.set_xlabel(name.split(" (")[1].rstrip(")").split(",")[0] + " (std.)")
            ax.set_ylabel(name.split(", ")[-1].rstrip(")") + " (std.)")
        json.dump({k: dict(A=v["A"]) for k, v in lens["planes"].items()}, open(ill / "e13-planes.json", "w"))
        save(fig, "e13-planes")

    if shares is not None:                              # E14 is read only when the efficiency check holds
        w, h = apply_style(10, 1.0, aspect=1.1)
        fig, axes = plt.subplots(1, 4, figsize=(w, h), sharey=True)
        for ax, g in zip(axes, GROUPS):
            heatmap_plot(ax, (100 * shares[g]).round(1).tolist(), x_labels=["h1", "h2", "h3", "h4"],
                         y_labels=names if ax is axes[0] else None, colorbar=ax is axes[-1])
            ax.set_xlabel(g)
        json.dump({g: (100 * shares[g]).round(2).tolist() for g in shares} | {"groups": names},
                  open(ill / "e14-shares.json", "w"))
        save(fig, "e14-shares")

    w, h = apply_style(10, 0.8)
    fig, ax = plt.subplots(figsize=(w, h))
    pts = lens["h11"].get("Goodwin (employment rate, wage share)|4")
    ax.axhline(0, color="0.7")
    labels = [k for k in lens["h11"] if k.endswith("|4")] + list(lens["h14"])
    vals = [lens["h11"][k]["rho"] for k in labels[:-2]] + [lens["h14"][k]["rho"] for k in labels[-2:]]
    lo = [lens["h11"][k]["lo"] for k in labels[:-2]] + [lens["h14"][k]["lo"] for k in labels[-2:]]
    hi = [lens["h11"][k]["hi"] for k in labels[:-2]] + [lens["h14"][k]["hi"] for k in labels[-2:]]
    ax.errorbar(range(len(vals)), vals, yerr=[np.array(vals) - lo, np.array(hi) - vals], fmt="o")
    ax.set_xticks(range(len(vals)), [k.replace("|4", " h4").split(" (")[0] for k in labels], rotation=30, ha="right")
    ax.set_ylabel("Spearman correlation")
    json.dump(dict(labels=labels, rho=vals, lo=lo, hi=hi, unused=bool(pts)), open(ill / "e15-lenses.json", "w"))
    save(fig, "e15-lenses")


def main(argv=None):
    a = argparse.ArgumentParser(prog="heldout")
    sub = a.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay")
    r.add_argument("out")
    sub.add_parser("probe")
    p = sub.add_parser("run")
    p.add_argument("--authorization", required=True)
    p.add_argument("--fault", default=None, help="execution fault of a fold that did not finish (reruns only those)")
    p.add_argument("--jobs", type=int, default=len(FOLDS))
    sub.add_parser("report")
    sub.add_parser("check")
    o = a.parse_args(argv)
    if o.cmd == "replay":
        print(json.dumps({k: v for k, v in replay(Path(o.out)).items() if k != "run"}, indent=1))
    elif o.cmd == "probe":
        print(json.dumps(probe(), indent=1))
    elif o.cmd == "run":
        print(json.dumps(run(o.authorization, o.fault, o.jobs)["runs"], indent=1))
    elif o.cmd == "report":
        print(json.dumps(report(), indent=1))
    else:
        print(json.dumps(dict(code=check_model_code(), inputs=check_frozen_inputs()), indent=1))


if __name__ == "__main__":
    from Unemployment_Forecast import heldout as _module      # spawned fold workers pickle the package's functions
    _module.main()
