"""Exploratory, post hoc reading of the stored held-out forecasts: the data start against the zero start over all
economies, and one economy's share of the one-quarter gain over the pooled LSTNet. It refits nothing, decides no
hypothesis and supports no claim.

    PYTHONPATH=src python -m Unemployment_Forecast.data_start      writes Results/tables/data-start.md
"""
from __future__ import annotations

import numpy as np

from Unemployment_Forecast import heldout as H

HORIZONS = (1, 2, 3, 4)
ECONOMY = "COL"


def differences(a: dict, b: dict, h: int) -> dict:
    """{(country, origin, h): |error of a| - |error of b|} on the cells both hold at horizon `h`."""
    return {k: abs(a[k][0] - a[k][1]) - abs(b[k][0] - b[k][1]) for k in sorted(a.keys() & b.keys()) if k[2] == h}


def interval(diff: dict, unit, draws: int, seed: int = 0) -> list:
    """Two-sided 95% bootstrap interval of the mean difference, resampling the clusters that `unit` names."""
    clusters = {}
    for k, d in diff.items():
        total = clusters.setdefault(unit(k), [0.0, 0])
        total[0] += d
        total[1] += 1
    g = np.array([clusters[c] for c in sorted(clusters)], dtype=float)
    i = np.random.default_rng(seed).integers(0, len(g), (draws, len(g)))
    return np.quantile(g[i, 0].sum(1) / g[i, 1].sum(1), [0.025, 0.975]).tolist()


def contrast(data: dict, zero: dict, h: int, draws: int = 2000) -> dict:
    diff = differences(data, zero, h)
    mae = lambda cells: sum(abs(cells[k][0] - cells[k][1]) for k in diff) / len(diff)
    return dict(h=h, cells=len(diff), mae_data=mae(data), mae_zero=mae(zero), difference=sum(diff.values()) / len(diff),
                quarter_interval=interval(diff, lambda k: k[1] + k[2], draws),
                economy_interval=interval(diff, lambda k: k[0], draws))


def economy_share(hybrid: dict, other: dict, economy: str, h: int) -> dict:
    diff = differences(hybrid, other, h)
    rest = [d for k, d in diff.items() if k[0] != economy]
    own = sum(d for k, d in diff.items() if k[0] == economy)
    return dict(economy=economy, difference=sum(diff.values()) / len(diff),
                difference_without=sum(rest) / len(rest), share=own / sum(diff.values()))


def table(rows: list, share: dict) -> str:
    def pair(v):
        return f"[{v[0]:.3f}, {v[1]:.3f}]"

    md = ["### Data start minus zero start, all economies, 2023-2025 (exploratory, post hoc; decides nothing)", "",
          "Seed-mean forecasts; absolute error in pp; two-sided 95% intervals, 2,000 draws, seed 0.", "",
          "| h | cells | MAE data start | MAE zero start | difference | quarter bootstrap | economy bootstrap |",
          "|---|---|---|---|---|---|---|"]
    md += [f"| {r['h']} | {r['cells']} | {r['mae_data']:.3f} | {r['mae_zero']:.3f} | {r['difference']:.3f} | {pair(r['quarter_interval'])} | "
           f"{pair(r['economy_interval'])} |" for r in rows]
    md += ["", f"One-quarter gain over the pooled LSTNet: {share['difference']:.3f} pp; {share['economy']} supplies "
           f"{100 * share['share']:.1f}% of it; without {share['economy']} it is {share['difference_without']:.3f} pp.",
           ""]
    return "\n".join(md)


def main() -> None:
    data = H.forecasts("predictions.csv", "final")
    zero = H.forecasts("predictions.csv", "zero start")
    lstnet = H.forecasts("comparators.csv", "LSTNet (pooled)")
    out = H.RESULTS / "tables" / "data-start.md"
    out.write_text(table([contrast(data, zero, h) for h in HORIZONS],
                         economy_share(data, lstnet, ECONOMY, h=1)))
    print(out.read_text())


if __name__ == "__main__":
    main()
