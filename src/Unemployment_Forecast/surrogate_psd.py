"""E13 surrogate check of the port-Hamiltonian reading (protocol v13, exploratory and post hoc).

On the same 500 Slutsky-Yule surrogate draws of each moving-average plane that the held-out run recorded
(generator seeded with zero and consumed in the order of the development checks C4 then C5), record the share of
draws whose fitted R = -(A + A')/2 is positive semidefinite and the share whose smallest eigenvalue of R is at
least the observed one. The reading is "distinguished from smoothing" only when that second share is below 0.05.
It decides no hypothesis and leaves the H10 verdict unchanged.

Usage: <venv python> -m Unemployment_Forecast.surrogate_psd run
"""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

__provenance__ = {"experiments": ["E13"], "equations": [8]}

ROOT = Path(__file__).resolve().parents[4]
PIPELINE = ROOT / "datasets" / "mixed-panel"
RAW = PIPELINE / "raw-v05"
PRODUCT = Path(__file__).resolve().parents[2] / "Unemployment-Forecast-Heldout"
RESULTS = PRODUCT / "Results"
ALPHA = 0.05
TOL = 6e-4  # the recorded ranges are printed to three decimals


def rmin(A) -> float:
    """Smallest eigenvalue of the symmetric part R = -(A + A')/2."""
    A = np.asarray(A, dtype=float)
    return float(np.linalg.eigvalsh(-(A + A.T) / 2)[0])


def shares(mins, observed: float) -> tuple:
    """(share of draws with R positive semidefinite, share with smallest eigenvalue of R >= observed)."""
    mins = np.asarray(mins, dtype=float)
    return float(np.mean(mins >= 0)), float(np.mean(mins >= observed))


def reading(at_least: float) -> str:
    return "distinguished from smoothing" if at_least < ALPHA else "not distinguished from smoothing"


def _range(text):
    lo, hi = re.search(r"\[([+-]?\d+\.\d+), ([+-]?\d+\.\d+)\]", text).groups()
    return float(lo), float(hi)


def reproduces(row: str, w_range, d_range) -> bool:
    """The redrawn surrogate rotation and decay ranges equal the recorded E13 row to its printed precision."""
    cells = [c.strip() for c in row.strip().strip("|").split("|")]
    rec = (_range(cells[2]), _range(cells[5]))
    new = (tuple(w_range), tuple(d_range))
    return all(abs(a - b) <= TOL for r, n in zip(rec, new) for a, b in zip(r, n))


CHILD = r'''
import io, contextlib, json, os, sys, numpy as np
sys.path.insert(0, os.getcwd())
import explain3 as e3, checks as c, mixed as m
out = {}
rng = np.random.default_rng(0)
with contextlib.redirect_stdout(io.StringIO()):
    e3.main()
    c.c4(rng)                     # consume the generator exactly as the recorded run did before C5
for name, pair in e3.PLANES.items():   # a copy of checks.c5 that also keeps the surrogate A
    Z, DZ, own = c.build(pair, "moving average")
    A, w, d = e3.fit(Z, DZ)
    seqs = {}
    for cc in m.COUNTRY:
        s = e3.averages(cc, pair, m.CUTOFF)
        if len(s) < 16:
            continue
        ks = sorted(s)
        mu, sd = np.mean(list(s.values()), 0), np.std(list(s.values()), 0)
        x = np.array([(s[k] - mu) / sd for k in ks])
        steps = [i for i in range(len(ks) - 1) if ks[i + 1] == ks[i] + 1 and not e3.brk(cc, ks[i + 1], pair)]
        seqs[cc] = (x, steps)
    ws, ds, mins = [], [], []
    for _ in range(500):
        Zs, DZs = [], []
        for x, steps in seqs.values():
            n = len(x)
            sh = int(rng.integers(8, n - 8)) if n > 16 else 0
            y = np.roll(x[:, 1], -sh)
            for i in steps:
                j = (i + 1) % n
                Zs.append((x[i, 0], y[i]))
                DZs.append((x[j, 0] - x[i, 0], y[j] - y[i]))
        As, a, b = e3.fit(np.array(Zs), np.array(DZs))
        ws.append(a); ds.append(b)
        mins.append(float(np.linalg.eigvalsh(-(As + As.T) / 2)[0]))
    out[name] = dict(observed_min=float(np.linalg.eigvalsh(-(A + A.T) / 2)[0]), mins=mins,
                     w_range=[float(np.percentile(ws, 2.5)), float(np.percentile(ws, 97.5))],
                     d_range=[float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))])
json.dump(out, open(sys.argv[1], "w"))
'''


def child() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        script, out = Path(tmp) / "child.py", Path(tmp) / "out.json"
        script.write_text(CHILD)
        env = dict(os.environ, MIXED_PANEL_EUROSTAT_RAW=str(RAW / "eurostat"))
        subprocess.run([sys.executable, str(script), str(out)], cwd=PIPELINE, env=env, check=True)
        return json.loads(out.read_text())


def run() -> dict:
    recorded = (RESULTS / "tables" / "e13.md").read_text().split("Slutsky-Yule surrogates")[1]
    rows = {r.split("|")[1].strip(): r for r in recorded.splitlines() if r.startswith("| ") and "[" in r}
    obs_psd = {r["comparison"]: r["psd_share"] for r in json.loads((RESULTS / "significance.json").read_text())
               if r.get("experiment") == "E13"}
    res, lines = {}, []
    for name, v in child().items():
        if not reproduces(rows[name], v["w_range"], v["d_range"]):
            raise SystemExit(f"surrogate draws do not reproduce the recorded E13 row for {name}")
        psd, at_least = shares(v["mins"], v["observed_min"])
        slug = name.split(" (")[0].lower().replace(" ", "-")
        observed = obs_psd.get(f"E13-H10-decay-{slug}")
        res[name] = dict(observed_min_eig_R=v["observed_min"], observed_psd_share_bootstrap=observed,
                         surrogate_psd_share=psd, surrogate_share_at_least_observed=at_least,
                         reading=reading(at_least), draws=len(v["mins"]))
        lines.append(f"| {name} | Moving average | {observed:.2f} | {v['observed_min']:+.3f} | {psd:.3f} | "
                     f"{at_least:.3f} | {reading(at_least)} |")
    out = RESULTS / "e13-psd"
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(dict(protocol="v13", experiment="E13", exploratory=True,
                                                      alpha=ALPHA, draws=500, generator_seed=0,
                                                      reproduction="surrogate rotation and decay ranges equal the "
                                                                   "recorded E13 rows", planes=res), indent=1))
    (out / "tables" / "e13-psd.md").write_text(
        "### E13 (v13, exploratory). Surrogate check of the port-Hamiltonian reading (500 draws, seed 0)\n\n"
        "| Plane | Treatment | Observed PSD share of R (bootstrap) | Observed smallest eigenvalue of R | "
        "Surrogate PSD share of R | Share of surrogates with smallest eigenvalue of R at least the observed | "
        "Reading |\n|---|---|---|---|---|---|---|\n" + "\n".join(lines) + "\n")
    return res


if __name__ == "__main__" and sys.argv[1:] == ["run"]:
    print(json.dumps(run(), indent=1))
