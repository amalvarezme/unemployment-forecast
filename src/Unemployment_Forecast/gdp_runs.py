"""Fits of experiments protocol v15 (E21-E25): the frozen folds with and without GDP growth.

Every model, rule and fold is the existing code (`heldout.run_fold`, `readings.fit_fold`, `trajectory.refit_heldout`,
`final.train`); GDP growth enters through `gdp_input.channel`. Nothing on 2026, nothing with GDP on 2023-2025 and no
GDP download past 2022 Q4 happens until protocol v16 is published (its E21-E25 are those of v15).

Commands (target interpreter, from the repository root, with PYTHONPATH=src and one thread per process):
    python -m Unemployment_Forecast.gdp_runs check-nogdp OUT          fold 2023 without GDP against the stored run
    python -m Unemployment_Forecast.gdp_runs check-pilot OUT [--fold Y]
                                                                      one development fold on the pilot's GDP file
                                                                      against arm B (also the timing probe)
    python -m Unemployment_Forecast.gdp_runs download                 the one new GDP download (needs v16)
    python -m Unemployment_Forecast.gdp_runs run [--jobs 16]          every fit of E21-E25; finished folds are kept
    python -m Unemployment_Forecast.gdp_runs moves                    development predictions, new download vs arm B
    python -m Unemployment_Forecast.gdp_readings e21|e22|e23|e24|e25  the readings; e21 first
"""
from __future__ import annotations

import argparse
import csv
import datetime
import importlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import as_completed
from pathlib import Path

import numpy as np

from Unemployment_Forecast import gdp_input as G
from Unemployment_Forecast import heldout as H
from Unemployment_Forecast import readings as Rd
from Unemployment_Forecast import trajectory as T

PROTOCOL_FILE = H.ROOT / "experiments" / "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v16.md"
PILOT = H.ROOT / "datasets" / "gdp-pilot"
FLOW_PILOT = H.ROOT / "datasets" / "flow-model-pilot"
DEV_FOLDS = T.DEV_FOLDS
FRESH = 2026
FRESH_CUTOFF = 2026 * 4 + 3                 # targets 2026 Q1 to Q3
DOWNLOAD_LAST = 2026 * 4 + 2                # 2026 Q3
ARMS = ("lag", "placebo")
ARM_FOLDS = H.FOLDS + (FRESH,)
FULL = lambda m: m.RATES + m.STRUCTURE + m.FLOWS
LOCAL_LINEAR = "local linear, per country"
FOLDER_OF = {"LSTNet (pooled)": "lstnet", "pooled ridge": "seasonal",
             "pooled ridge + country seasonal effects": "seasonal"}


def require_protocol() -> None:
    if not Path(PROTOCOL_FILE).exists():
        raise SystemExit(f"V16_GATE: {Path(PROTOCOL_FILE).name} does not exist; nothing on 2026, no GDP past 2022 Q4 "
                         "and no 2023-2025 scoring with GDP before it is published")


# ---------------------------------------------------------------- places (all under Results/, read at call time)

def where(name: str) -> Path:
    return H.RESULTS / name


def gdp_root() -> Path:
    """The E23 run in the shape of `heldout.RESULTS` (runs/, e16/, e19/, ...)."""
    return where("e23") / "gdp"


def dev_root() -> Path:
    """The E23 development folds in the shape of datasets/mixed-panel/Results."""
    return where("e23") / "dev"


def run_2026(gdp: bool = True) -> Path:
    return where("e21" if gdp else "e22") / "runs" / str(FRESH)


def raw_gdp() -> Path:
    return where("e21") / "raw" / "gdp"


def fold_path(kind: str, year: int) -> Path:
    if kind == "nogdp":
        return run_2026(gdp=False)
    if kind == "gdp":
        if year == FRESH:
            return run_2026()
        return gdp_root() / "runs" / str(year) if year in H.FOLDS else where("e23") / "folds" / str(year)
    if kind == "new":
        return gdp_root() / "e19" / "folds" / str(year)
    if kind == "profile":
        return dev_root() / "final-profile2022"
    return where("e24") / "runs" / kind / str(year)


def cutoff_of(year: int) -> int:
    return FRESH_CUTOFF if year == FRESH else H.WINDOW[1]


# ---------------------------------------------------------------- one fit

def protocol() -> dict:
    """The published protocol every result is bound to: its name and sha256 (None before it exists)."""
    path = Path(PROTOCOL_FILE)
    return dict(protocol=path.name, protocol_sha256=H.sha256(path) if path.exists() else None)


def stamp() -> dict:
    return dict(**protocol(), git=H.git_state(), module=H.sha256(Path(__file__)), gdp_input=H.sha256(Path(G.__file__)),
                finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())


def local_linear_rows(ns, year: int) -> list:
    """The per-country local linear model with GDP growth (reported apart), by `mixed.evaluate` with the pilot's
    regression in place of its own and no other fit."""
    panel = ns.m.load()
    d = ns.m.samples(panel, FULL(ns.m))
    saved = ns.m.local_linear, ns.m.sarima_h1
    ns.m.local_linear = lambda d_, tr, ev: G.local_linear(ns.m, d_, tr, ev)
    ns.m.sarima_h1 = lambda panel_, d_, ev: np.full(len(ev), np.nan)
    try:
        rows = ns.m.evaluate(panel, d, year, encoders=(), kinds=())
    finally:
        ns.m.local_linear, ns.m.sarima_h1 = saved
    return [r for r in rows if r["model"] == LOCAL_LINEAR]


def add_all_outcomes(ns, year: int, out: Path) -> None:
    """`__y_all__`: the outcome of every horizon of the evaluated origins, which E16 reads on development folds."""
    d = ns.sz.prepare()
    with np.load(out / "unrounded.npz") as z:
        preds = dict(z)
    ev = ns.final.setup(d, year)["ev"]
    assert [f"{d['keys'][k][0]}|{d['keys'][k][1]}" for k in ev] == [str(k) for k in preds["__keys__"]]
    preds["__y_all__"] = d["y"][ev] + d["base"][ev][:, None]
    np.savez_compressed(out / "unrounded.npz", **preds)


def record(ns, year: int, out: Path, rec) -> None:
    """Per-seed checkpoints, per-epoch losses and unrounded forecasts of the recorded fits (shared reporting)."""
    keys = H.net_keys(rec.nets, "hybrid")
    H.write_csv(out / "losses.csv", H.loss_rows(year, rec))
    np.savez_compressed(out / "unrounded.npz", **H.unrounded(ns, ns.sz.prepare(), year, rec.nets, keys))
    ns.torch.save({k: {n: v.detach().clone() for n, v in net.state_dict().items()}
                   for k, (_, _, _, net) in zip(keys, rec.nets)}, out / "checkpoints.pt")


def hybrid_only(ns, year: int, out: Path) -> None:
    """The scored hybrid alone (data start, three seeds), as `final.evaluate` fits it: the E24 arms."""
    d = ns.sz.prepare()
    s = ns.final.setup(d, year)
    b = ns.ph.tensors(d, s["ev"], s["stats"], d["y"])
    rows = []
    for seed in ns.m.SEEDS:
        net, chosen = ns.final.train(d, s, seed)
        with ns.torch.no_grad():
            ns.final.emit(d, year, s, "final", seed, net.forward_all(*b[:7]).numpy(), chosen, rows)
    H.write_csv(out / "predictions.csv", rows)


def fit(kind: str, year: int, out: Path, series: dict | None, cutoff: int) -> None:
    """One job into `out`. kind: "gdp" or "nogdp" (the whole fold), "new" (E19), "profile" (E12, trained through
    2022), "lag" or "placebo" (E24, hybrid only)."""
    t0 = time.time()
    ns = H.pipeline(cutoff)
    lag = 0
    if kind in ARMS:
        series, lag = G.arm_series(series, kind)
    out.mkdir(parents=True, exist_ok=True)
    with G.channel(ns, None if kind == "nogdp" else series, lag):
        if kind in ("gdp", "nogdp"):
            out.rmdir()                                   # run_fold creates the folder itself
            H.run_fold(ns, year, out)
            if kind == "gdp":
                add_all_outcomes(ns, year, out)
                H.write_csv(out / "local_linear_gdp.csv", local_linear_rows(ns, year))
        elif kind == "new":
            with H.Recorder(ns, "hybrid") as rec:
                Rd.fit_fold(ns, year, out)
            record(ns, year, out, rec)
            H.write_csv(out / "local_linear_gdp.csv", local_linear_rows(ns, year))
        elif kind == "profile":
            d = ns.sz.prepare()
            s = ns.final.setup(d, 2023)
            prof = {f"final|{seed}": ns.final.profile(ns.final.train(d, s, seed)[0]) for seed in ns.m.SEEDS}
            np.savez_compressed(out / "profiles.npz", countries=np.array(list(ns.m.COUNTRY)), **prof)
        else:
            with H.Recorder(ns, "hybrid") as rec:
                hybrid_only(ns, year, out)
            record(ns, year, out, rec)
    if kind not in ("gdp", "nogdp"):
        (out / f"{'job' if kind == 'new' else 'run'}.json").write_text(json.dumps(
            dict(kind=kind, fold=year, cutoff=cutoff, seconds=round(time.time() - t0, 1), **stamp()), indent=1) + "\n")


def fold_job(kind: str, year: int, out: Path | None = None, raw: Path | None = None) -> str:
    """A gated job written whole or not at all; a finished one is kept, never refitted."""
    require_protocol()
    out = Path(out or fold_path(kind, year))
    if out.exists():
        return f"{kind} {year}: kept"
    cutoff = H.DEV_CUTOFF if kind == "profile" else cutoff_of(year)
    series = None if kind == "nogdp" else G.series(raw or raw_gdp(), cutoff)
    T.staged(lambda y, tmp: fit(kind, y, tmp, series, cutoff))(year, out)
    return f"{kind} {year}: fitted"


def comparator_refit(year: int) -> str:
    """E16's all-horizon comparators on a held-out fold with GDP, under its reproduction rule."""
    require_protocol()
    base, H.RESULTS = H.RESULTS, gdp_root()
    try:
        if T.refit_dir("heldout", year).exists():
            return f"comparators {year}: kept"
        series = G.series(base / "e21" / "raw" / "gdp", cutoff_of(year))
        ns = H.pipeline(cutoff_of(year))
        with G.channel(ns, series):
            rep = T.refit_heldout(year)
        return f"comparators {year}: admitted {rep['admitted']}"
    finally:
        H.RESULTS = base


# ---------------------------------------------------------------- E25: the flow model, unchanged

def flow_modules() -> dict:
    """The flow-model pilot's modules, imported by their own names without touching other modules of those names."""
    names = ("data", "flow", "coverage", "run")
    saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    path = list(sys.path)
    sys.path.insert(0, str(FLOW_PILOT))
    try:
        mods = {n: importlib.import_module(n) for n in names}
    finally:
        sys.path[:] = path
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(saved)
    return mods


def flow_rows(mods: dict) -> list:
    """The pilot's own rows for folds 2023-2026, its date window opened from here and closed again. 2026 flows are
    inputs of 2026 origins; targets stop at 2026 Q3."""
    data = mods["data"]
    saved = data.CUTOFF, data.FOLDS
    data.CUTOFF, data.FOLDS = 2027 * 4, ARM_FOLDS
    try:
        rows = list(mods["run"].rows(*data.load()))
    finally:
        data.CUTOFF, data.FOLDS = saved
    return [r for r in rows if r["origin"] + r["h"] < FRESH_CUTOFF]


def flow() -> str:
    require_protocol()
    out = where("e25") / "flow"
    if out.exists():
        return "flow: kept"
    rows = flow_rows(flow_modules())

    def write(_, tmp):
        for y in ARM_FOLDS:
            (tmp / str(y)).mkdir()
            H.write_csv(tmp / str(y) / "predictions.csv", [r for r in rows if r["fold"] == y])
        code = {p.name: H.sha256(p) for p in sorted(FLOW_PILOT.glob("*.py"))}
        (tmp / "run.json").write_text(json.dumps(dict(rows=len(rows), pilot_code=code, **stamp()), indent=1) + "\n")
    T.staged(write)(0, out)
    return f"flow: {len(rows)} rows"


# ---------------------------------------------------------------- the development layout of E23

def layout(fold: Path, dev: Path, year: int) -> None:
    """One development fold in the folders of datasets/mixed-panel/Results, so that E11, E12, E14, E16 and E19 read
    it with the code they already have."""
    fold, dev = Path(fold), Path(dev)
    target = dev / "final" / str(year)
    target.mkdir(parents=True, exist_ok=True)
    for name in ("rows.csv", "predictions.csv", "shapley.npz", "profiles.npz", "run.json"):
        shutil.copyfile(fold / name, target / name)
    split = {"lstnet": [], "seasonal": [], "rolling": [], "arch": Rd.read_csv(fold / "factorial.csv")}
    for row in Rd.read_csv(fold / "comparators.csv"):
        split[FOLDER_OF.get(row["model"], "rolling")].append(row)
    for folder, rows in split.items():
        (dev / folder / str(year)).mkdir(parents=True, exist_ok=True)
        H.write_csv(dev / folder / str(year) / "predictions.csv", rows)


def dev_records() -> None:
    """The records E16 and E19 require of their development refits. With GDP the development forecasts are this
    run's own, so each is compared with itself (the unrounded arrays against the stored 4-decimal cells)."""
    base = H.RESULTS
    control = {}
    for year in DEV_FOLDS:
        fold = fold_path("gdp", year)
        layout(fold, dev_root(), year)
        out = gdp_root() / "e16" / "refits" / "dev" / str(year)
        out.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(fold / "unrounded.npz", out / "unrounded.npz")
        stored = {(int(r["seed"]), r["country"], int(r["origin"]), int(r["h"])): float(r["pred"])
            for r in Rd.read_csv(fold / "predictions.csv") if r["model"] == "final"}
        with np.load(fold / "unrounded.npz") as z:
            index = {str(k): i for i, k in enumerate(z["__keys__"])}
            arrays = {s: z[T.hybrid_key(s)] for s in T.SEEDS}
        ours = {(s, c, o, h): float(arrays[s][index[f"{c}|{o}"], h - 1]) for (s, c, o, h) in stored}
        models = {"hybrid (data start)": T.compare_cells(ours, stored)}
        rep = dict(refit="dev", fold=year, cutoff=cutoff_of(year), compared_with=f"its own predictions.csv "
                   f"({fold.relative_to(base)}): the development forecasts with GDP are this run's", models=models,
                   admitted=all(v["admitted"] for v in models.values()), seconds=0.0)
        (out / "reproduction.json").write_text(json.dumps(rep, indent=1) + "\n")
        control[str(year)] = {label: dict(admitted=True, largest_deviation=0.0) for label in Rd.MODELS}
    (gdp_root() / "e19").mkdir(parents=True, exist_ok=True)
    (gdp_root() / "e19" / "control.json").write_text(json.dumps(
        dict(admitted=True, decides="the development forecasts with GDP are this run's own refits", folds=control),
        indent=1) + "\n")


# ---------------------------------------------------------------- the whole run

def jobs_of() -> list:
    """Every fit, the long ones first."""
    full = [("gdp", FRESH), ("nogdp", FRESH)] + [("gdp", y) for y in reversed(DEV_FOLDS + H.FOLDS)]
    rest = [("new", y) for y in Rd.NEW_FOLDS] + [(a, y) for a in ARMS for y in ARM_FOLDS] + [("profile", 2023)]
    return full + rest


def pool(jobs: int):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    return ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1)


def schedule(ex) -> None:
    """Every fit and the flow model at once; a held-out comparator refit as soon as its fold with GDP is written,
    since it is compared with that fold's own forecasts."""
    first = {ex.submit(fold_job, kind, year): (kind, year) for kind, year in jobs_of()}
    later = [ex.submit(flow)]
    for done in as_completed(first):
        print(done.result(), flush=True)
        kind, year = first[done]
        if kind == "gdp" and year in H.FOLDS:
            later.append(ex.submit(comparator_refit, year))
    for done in as_completed(later):
        print(done.result(), flush=True)


def run(jobs: int = 16) -> dict:
    require_protocol()
    if not (raw_gdp() / "manifest.json").exists():
        raise SystemExit("GDP_MISSING: run `gdp_runs download` once first")
    start = time.time()
    code, inputs = H.check_model_code(), H.check_frozen_inputs()
    if not code["ok"] or not (inputs["ilostat_identical"] and inputs["flows_identical"] and inputs["panel_rebuilt_identical"]):
        raise SystemExit(f"PRECONDITION: code {code['differ']}, inputs {inputs}")
    manifest = dict(folds=dict(development=list(DEV_FOLDS), held_out=list(H.FOLDS), fresh=FRESH, e19=list(Rd.NEW_FOLDS)),
                    seeds=list(T.SEEDS), arms=["current"] + list(ARMS), jobs=[list(j) for j in jobs_of()],
                    raw_v05_manifest_sha256=inputs["manifest_sha256"], model_code=code,
                    gdp_manifest_sha256=H.sha256(raw_gdp() / "manifest.json"),
                    gdp_downloads=json.loads((raw_gdp() / "manifest.json").read_text()), **stamp())
    (where("e21") / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    with pool(min(jobs, 16)) as ex:
        schedule(ex)
    dev_records()
    out = dict(jobs=len(jobs_of()) + len(H.FOLDS) + 1, processes=min(jobs, 16), threads=1,
               wall_seconds=round(time.time() - start, 1), **stamp())
    (where("e21") / "run.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def download() -> dict:
    require_protocol()
    manifest = G.download(raw_gdp(), DOWNLOAD_LAST)
    shutil.copyfile(raw_gdp() / "manifest.json", where("e21") / "gdp-manifest.json")
    return manifest


# ---------------------------------------------------------------- checks

def cells(path: Path, model: str | None = None) -> dict:
    return {(r["model"], int(r["seed"]), r["country"], int(r["origin"]), int(r["h"])): float(r["pred"])
            for r in Rd.read_csv(path) if r["pred"] != "" and (model is None or r["model"] == model)}


def check_nogdp(out: Path) -> dict:
    """Fold 2023 without GDP through this module against the stored held-out run (0.001 pp)."""
    out = Path(out)
    fit("nogdp", 2023, out, None, cutoff_of(2023))
    stored = H.RESULTS / "runs" / "2023"
    rep = {name: T.compare_cells(cells(out / name), cells(stored / name))
           for name in ("predictions.csv", "comparators.csv", "factorial.csv")}
    a, b = np.load(out / "shapley.npz"), np.load(stored / "shapley.npz")
    rep["shapley"] = dict(largest_deviation=float(np.max(np.abs(a["phi"] - b["phi"]))),
                          admitted=bool(np.allclose(a["phi"], b["phi"], atol=T.TOLERANCE)))
    return dict(ok=all(v["admitted"] for v in rep.values()), files=rep)


def check_pilot(out: Path, year: int = 2022) -> dict:
    """One development fold (the whole fold) on the pilot's own GDP file, at the development cutoff, against arm B:
    the reproduction of E23 and the timing probe. No target from 2023 on is built."""
    out, t0 = Path(out), time.time()
    fit("gdp", year, out, G.series(PILOT / "raw", H.DEV_CUTOFF), H.DEV_CUTOFF)
    seconds = round(time.time() - t0, 1)
    arm_b = PILOT / "Results" / "B" / str(year) / "predictions.csv"
    rep = {"hybrid": T.compare_cells(cells(out / "predictions.csv", "final"), cells(arm_b, "final"))}
    ours = {k[1:]: v for k, v in cells(out / "comparators.csv", "pooled ridge").items()}
    rep["ridge"] = T.compare_cells(ours, {k[1:]: v for k, v in cells(arm_b, "ridge").items()})
    mine = {k[1:]: v for k, v in cells(out / "local_linear_gdp.csv").items()}
    rep["local linear"] = T.compare_cells(mine, {k[1:]: v for k, v in cells(arm_b, "local linear").items()})
    meta = json.loads((out / "run.json").read_text())
    return dict(fold=year, ok=all(v["admitted"] for v in rep.values()), models=rep, seconds=seconds,
                efficiency_max_residual=meta["efficiency_max_residual"])


def moves() -> dict:
    """How much the development predictions of the hybrid move from the pilot's GDP file (arm B) to the new one."""
    out = {}
    for year in DEV_FOLDS:
        a = cells(fold_path("gdp", year) / "predictions.csv", "final")
        b = cells(PILOT / "Results" / "B" / str(year) / "predictions.csv", "final")
        d = [abs(a[k] - b[k]) for k in a.keys() & b.keys()]
        out[str(year)] = dict(cells=len(d), missing=len(b) - len(d), largest=max(d), mean=float(np.mean(d)))
    (where("e23") / "moves.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def main(argv=None):
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    a = argparse.ArgumentParser(prog="Unemployment_Forecast.gdp_runs", description="fits of protocol v15, E21-E25")
    sub = a.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check-nogdp", help="fold 2023 without GDP against the stored run").add_argument("out")
    p = sub.add_parser("check-pilot", help="one development fold on the pilot's GDP against arm B")
    p.add_argument("out")
    p.add_argument("--fold", type=int, default=2022, choices=DEV_FOLDS)
    sub.add_parser("download", help="the one new GDP download (needs protocol v16)")
    sub.add_parser("run", help="every fit of E21-E25 (needs protocol v16)").add_argument("--jobs", type=int, default=16)
    sub.add_parser("moves", help="development predictions, new download against arm B")
    o = a.parse_args(argv)
    if o.cmd == "check-nogdp":
        result = check_nogdp(o.out)
    elif o.cmd == "check-pilot":
        result = check_pilot(o.out, o.fold)
    elif o.cmd == "download":
        result = [{k: v for k, v in i.items() if k in ("file", "bytes", "error")} for i in download()["sources"]]
    elif o.cmd == "run":
        result = run(o.jobs)
    else:
        result = moves()
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    from Unemployment_Forecast import gdp_runs as _module      # spawned workers pickle the package's functions
    _module.main()
