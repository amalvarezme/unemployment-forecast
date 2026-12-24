"""Phase planes of four-quarter averages read by group of economies and by economy, through 2022; PSANH is not involved.

Not declared in v22; added at the request of the operator once the results were known. The fit, the bootstrap and the
surrogates are those of the pooled planes (explain3.py and check C5 of the pipeline), applied to subsets of economies:
  groups     Europe, the Balkans and Latin America (Pacific Alliance and the rest together);
  economies  each economy alone; its surrogate p-value counts every admissible shift once, since few exist, and is corrected
             by Benjamini and Hochberg over all economies and planes;
  contrast   rotation of each group minus that of the other economies, with a bootstrap over economies within each side.
A group with fewer than ten economies is inconclusive by the rule of the pooled planes.

Usage: python -m Unemployment_Forecast.planes_by_group
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

from . import evaluation as E
from . import heldout as H
from . import readings as R

OUT, DRAWS, FLOOR = H.RESULTS / "e32" / "planes_by_group.json", 500, 10
EXPORT = r'''
import json, os, sys
sys.path.insert(0, os.getcwd())
import numpy as np, mixed as m
m.CUTOFF = 2023 * 4
import explain3 as e3
out = {}
for name, pair in e3.PLANES.items():
    out[name] = {}
    for c in m.COUNTRY:
        s = e3.averages(c, pair, m.CUTOFF)
        if len(s) < 16:
            continue
        ks = sorted(s)
        mu, sd = np.mean(list(s.values()), 0), np.std(list(s.values()), 0)
        steps = [i for i in range(len(ks) - 1) if ks[i + 1] == ks[i] + 1 and not e3.brk(c, ks[i + 1], pair)]
        out[name][c] = dict(z=[((s[k] - mu) / sd).tolist() for k in ks], steps=steps)
json.dump(out, sys.stdout)
'''


def trajectories() -> dict:
    env = dict(os.environ, MIXED_PANEL_EUROSTAT_RAW=str(H.RAW / "eurostat"), PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-c", EXPORT], capture_output=True, text=True, cwd=H.PIPELINE, env=env, check=True)
    return json.loads(r.stdout[r.stdout.index("{"):])


def moments(x: np.ndarray, y: np.ndarray, steps: np.ndarray) -> tuple:
    """Normal equations of one economy, so that a pooled fit is a sum: (Z'Z, Z'dZ)."""
    n = len(x)
    z, nxt = np.stack([x, y], 1), (steps + 1) % n
    return z[steps].T @ z[steps], z[steps].T @ (z[nxt] - z[steps])


def solve(parts: list) -> np.ndarray:
    return np.linalg.solve(sum(p[0] for p in parts), sum(p[1] for p in parts)).T


def rotation(A: np.ndarray) -> float:
    return float((A[1, 0] - A[0, 1]) / 2)


def reading(units: dict, rng) -> dict:
    """Pooled fit of the economies in `units`, bootstrap over economies and surrogate share of its rotation."""
    names = sorted(units)
    own = {c: moments(*units[c]) for c in names}
    A = solve([own[c] for c in names])
    w, ev = rotation(A), np.linalg.eigvals(A)
    draws = [solve([own[names[i]] for i in rng.integers(0, len(names), len(names))]) for _ in range(DRAWS)] if len(names) > 1 else []
    fake = []
    for _ in range(DRAWS):
        parts = []
        for x, y, steps in units.values():
            n = len(x)
            parts.append(moments(x, np.roll(y, -int(rng.integers(8, n - 8)) if n > 16 else 0), steps))
        fake.append(abs(rotation(solve(parts))))
    spiral = bool(abs(ev[0].imag) > 1e-9 and ev[0].real < 0)
    return dict(economies=len(names), pairs=int(sum(len(u[2]) for u in units.values())), rotation=w, real=float(ev[0].real), imaginary=float(abs(ev[0].imag)),
                spiral=spiral, years=float(2 * np.pi / abs(ev[0].imag) / 4) if abs(ev[0].imag) > 1e-9 else None,
                interval=np.quantile([rotation(a) for a in draws], [.025, .975]).tolist() if draws else None,
                decay_interval=np.quantile([-np.trace(a) / 2 for a in draws], [.025, .975]).tolist() if draws else None,
                surrogate=float(np.mean(np.array(fake) >= abs(w))))


def every_shift(x: np.ndarray, y: np.ndarray, steps: np.ndarray) -> float:
    """Share of the admissible shifts of one economy whose rotation reaches the observed one, the observed one included."""
    w, n = abs(rotation(solve([moments(x, y, steps)]))), len(x)
    fake = [abs(rotation(solve([moments(x, np.roll(y, -s), steps)]))) for s in range(8, n - 8)]
    return (1 + sum(f >= w for f in fake)) / (1 + len(fake))


def alone(unit: tuple) -> dict:
    A = solve([moments(*unit)])
    ev = np.linalg.eigvals(A)
    turning = abs(ev[0].imag) > 1e-9
    return dict(quarters=len(unit[0]), rotation=rotation(A), spiral=bool(turning and ev[0].real < 0),
                years=float(2 * np.pi / abs(ev[0].imag) / 4) if turning else None, surrogate=every_shift(*unit))


def contrast(units: dict, inside: set, rng) -> dict:
    """Rotation of a group minus that of the other economies."""
    sides = [[moments(*units[c]) for c in sorted(units) if (c in inside) == flag] for flag in (True, False)]
    pick = lambda s: [s[i] for i in rng.integers(0, len(s), len(s))]
    draws = [rotation(solve(pick(sides[0]))) - rotation(solve(pick(sides[1]))) for _ in range(DRAWS)]
    return dict(difference=rotation(solve(sides[0])) - rotation(solve(sides[1])), interval=np.quantile(draws, [.025, .975]).tolist())


def report() -> dict:
    side, out = {c: "Latin America" if g not in ("Europe", "Balkans") else g for c, g in R.groups().items()}, {}
    for name, eco in trajectories().items():
        units = {c: (np.array(v["z"])[:, 0], np.array(v["z"])[:, 1], np.array(v["steps"], int)) for c, v in eco.items()}
        units = {c: u for c, u in units.items() if len(u[2])}
        rng = np.random.default_rng(0)
        d = dict(pooled=reading(units, rng), groups={}, contrasts={}, economies={})
        for g in ("Europe", "Balkans", "Latin America"):
            inside = {c for c in units if side[c] == g}
            if inside:
                part = reading({c: units[c] for c in inside}, rng)
                sign = np.sign(d["pooled"]["rotation"])
                part["with_pooled_sign"] = sum(np.sign(rotation(solve([moments(*units[c])]))) == sign for c in inside).item()
                part["conclusive"] = len(inside) >= FLOOR
                d["groups"][g] = part
            if 2 <= len(inside) < len(units) - 1:
                d["contrasts"][g] = contrast(units, inside, rng)
        d["economies"] = {c: dict(group=side[c], **alone(units[c])) for c in sorted(units)}
        out[name] = d
    cells = [(n, c) for n in out for c in out[n]["economies"]]
    for (n, c), q in zip(cells, E.benjamini_hochberg([out[n]["economies"][c]["surrogate"] for n, c in cells])):
        out[n]["economies"][c]["surrogate_bh"] = float(q)
    OUT.write_text(json.dumps(dict(declared=False, note=" ".join(__doc__.split("\n\n")[1].split()), git=H.git_state(), draws=DRAWS, planes=out), indent=1) + "\n")
    return out


if __name__ == "__main__":
    for n, d in report().items():
        for k, r in [("pooled", d["pooled"]), *d["groups"].items()]:
            print(n[:12], k, {a: (np.round(b, 3).tolist() if b is not None and not isinstance(b, bool) else b) for a, b in r.items()})
        print("   contrasts", {k: [round(v["difference"], 3), np.round(v["interval"], 3).tolist()] for k, v in d["contrasts"].items()})
        print("   economies", {c: (r["quarters"], round(r["rotation"], 2), r["spiral"], round(r["years"] or 0, 1), round(r["surrogate"], 3), round(r["surrogate_bh"], 3)) for c, r in d["economies"].items()})
