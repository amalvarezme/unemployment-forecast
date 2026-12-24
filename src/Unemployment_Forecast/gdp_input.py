"""GDP growth as one more masked input (experiments protocol v15, E21-E25), ported from datasets/gdp-pilot.

The series, the transformation and the timing are those of arm B of the development pilot: four-quarter log growth of
chain-linked real GDP, times 100, up to the origin quarter (arm C: one quarter earlier; arm D: another economy's).
`channel` adds it to the frozen pipeline by patching names while it is active and restores them on exit; without a
series nothing is patched, so every earlier result is reproduced. The frozen pipeline is never edited.
"""
from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlencode

import numpy as np

__provenance__ = {"experiments": ["E21", "E23", "E24"], "source": "datasets/gdp-pilot (arms B, C, D)",
                  "invariants": ["gdp_never_later_than_the_origin", "missing_series_is_masked",
                                 "without_a_series_the_pipeline_is_unchanged", "placebo_permutation_of_the_pilot"]}

GROUP = "GDP growth"
FEATURE = "gdp"
EUROPE = tuple("AUT BEL CHE CYP CZE DEU FIN GRC HUN ITA LTU NLD NOR POL PRT ROU SVN SWE TUR SRB MNE MKD".split())
GEO = dict(zip(EUROPE, "AT BE CH CY CZ DE FI EL HU IT LT NL NO PL PT RO SI SE TR RS ME MK".split()))
LATAM = ("COL", "CHL", "MEX", "PER", "URY", "DOM")
#: economies the pilot had a series for (the Dominican Republic has none); the placebo permutes exactly these
SERIES_ECONOMIES = tuple(sorted(EUROPE + LATAM[:-1]))
S_ADJ = ("NSA", "SCA", "SA")
UNITS = ("CLV_I10", "CLV10_MNAC", "CLV_I15", "CLV15_MNAC", "CLV_I20", "CLV20_MNAC")
WB = ("NYGDPMKTPSAKD", "NYGDPMKTPSAKN")
LL_LAGS = 4
EUROSTAT = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/namq_10_gdp?"
LICENSE = dict(eurostat="Eurostat reuse policy (Commission Decision 2011/833/EU): reuse authorised with source "
                        "acknowledgement; https://ec.europa.eu/eurostat/help/copyright-notice",
               worldbank="CC BY 4.0, Global Economic Monitor; https://datacatalog.worldbank.org/search/dataset/0037798")


def quarter(text: str) -> int:
    year, q = text.replace("-", "").split("Q")
    return int(year) * 4 + int(q) - 1


# ---------------------------------------------------------------- the download

def requests(last: int):
    """(provider, file, url) of every request, ending at quarter `last`."""
    end = (last // 4, last % 4 + 1)
    for c, g in GEO.items():
        query = [("format", "JSON"), ("na_item", "B1GQ"), ("geo", g)] + [("s_adj", a) for a in S_ADJ] + \
                [("unit", u) for u in UNITS] + [("sinceTimePeriod", "1997-Q1"), ("untilTimePeriod", "%d-Q%d" % end)]
        yield "eurostat", f"eurostat/{c}.json", EUROSTAT + urlencode(query)
    for ind in WB:
        yield "worldbank", f"worldbank/{ind}.json", (
            f"https://api.worldbank.org/v2/country/{';'.join(LATAM)}/indicator/{ind}?"
            "source=15&format=json&per_page=5000&date=1997Q1:%dQ%d" % end)


def download(raw: Path, last: int) -> dict:
    """Fetch into `raw` and return the manifest (URL, time and hash of every file); an existing one is refused."""
    raw = Path(raw)
    if (raw / "manifest.json").exists():
        raise SystemExit(f"GDP_ALREADY_DOWNLOADED: {raw}")
    items = []
    for provider, name, url in requests(last):
        path = raw / name
        path.parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        item = dict(file=name, url=url, timestamp=stamp, provider=provider, license=LICENSE[provider])
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-client"})
            with urllib.request.urlopen(req, timeout=120) as response:
                body = response.read()
            path.write_bytes(body)
            item.update(bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
        except urllib.error.HTTPError as e:                  # recorded and left masked; never worked around
            item.update(error=f"HTTP {e.code}")
        items.append(item)
    manifest = dict(last_quarter="%dQ%d" % (last // 4, last % 4 + 1), sources=items)
    (raw / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


# ---------------------------------------------------------------- series

def cut(levels: dict, cutoff: int) -> dict:
    return {q: v for q, v in levels.items() if q < cutoff}


def growth(levels: dict) -> dict:
    """Four-quarter log growth of the level, times 100."""
    return {q: float(100 * np.log(v / levels[q - 4])) for q, v in levels.items() if q - 4 in levels}


def pick(j: dict, cutoff: int):
    """(adjustment, unit, {quarter: level}) of one economy's JSON-stat reply, or None without data: the first
    adjustment in S_ADJ with data, then its unit with most quarters (ties: order of UNITS)."""
    ids, size = j["id"], j["size"]
    cats = {d: j["dimension"][d]["category"]["index"] for d in ids}

    def cell(**at):
        i = 0
        for d, n in zip(ids, size):
            i = i * n + (cats[d][at[d]] if d in at else 0)
        return j["value"].get(str(i))
    for a in S_ADJ:
        found = []
        for u in UNITS:
            if a in cats["s_adj"] and u in cats["unit"]:
                lv = cut({quarter(p): cell(s_adj=a, unit=u, time=p) for p in cats["time"]}, cutoff)
                found.append((u, {q: v for q, v in sorted(lv.items()) if v is not None}))
        if any(lv for _, lv in found):
            u, lv = max(found, key=lambda x: len(x[1]))
            return a, u, lv
    return None


def levels(raw: Path, cutoff: int) -> dict:
    """economy -> dict(source, adjustment, unit, levels before `cutoff`) from `raw`, checksums verified."""
    raw = Path(raw)
    items = json.loads((raw / "manifest.json").read_text())["sources"]
    for i in items:
        if "sha256" in i and hashlib.sha256((raw / i["file"]).read_bytes()).hexdigest() != i["sha256"]:
            raise SystemExit(f"GDP_RAW_CHANGED: {raw / i['file']}")
    out = {}
    for i in items:
        if i["provider"] == "eurostat" and "sha256" in i:
            found = pick(json.loads((raw / i["file"]).read_text()), cutoff)
            if found:
                out[Path(i["file"]).stem] = dict(source="Eurostat namq_10_gdp", adjustment=found[0], unit=found[1],
                                                 levels=found[2])
    for ind in WB:                                           # first indicator with data wins, per economy
        path = raw / "worldbank" / f"{ind}.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text())[1]
        for c in LATAM:
            lv = cut({quarter(r["date"]): r["value"] for r in rows
                      if r["country"]["id"] == c and r["value"] is not None}, cutoff)
            if lv and c not in out:
                out[c] = dict(source="World Bank GEM", adjustment="SA", unit=ind, levels=dict(sorted(lv.items())))
    return out


def series(raw: Path, cutoff: int) -> dict:
    return {c: growth(v["levels"]) for c, v in levels(raw, cutoff).items()}


def derangement(names, seed: int = 0) -> dict:
    """One permutation of the names without fixed points: redraw until none is left."""
    names = sorted(names)
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(len(names))
        if (p != np.arange(len(names))).all():
            return {names[i]: names[j] for i, j in enumerate(p)}


def placebo(series: dict) -> dict:
    """Arm D: each economy gets the growth of another, by the pilot's permutation (seed 0 over its economies)."""
    if tuple(sorted(series)) != SERIES_ECONOMIES:
        raise SystemExit(f"GDP_ECONOMIES: the placebo permutes the pilot's economies, got {sorted(series)}")
    perm = derangement(series, seed=0)
    return {c: series[perm[c]] for c in series}


def arm_series(series_: dict, arm: str) -> tuple:
    """(series, lag) of one arm: "current" (B), "lag" (C) or "placebo" (D)."""
    if arm == "placebo":
        return placebo(series_), 0
    return series_, {"current": 0, "lag": 1}[arm]


def augment(panel: dict, series_: dict, lag: int, cutoff: int) -> dict:
    """A copy of the panel whose quarter k carries the growth of quarter k - lag (NaN where unknown)."""
    assert all(q < cutoff for s in series_.values() for q in s), "GDP at or after the cutoff"
    return {(c, q): dict(row, **{FEATURE: series_.get(c, {}).get(q - lag, np.nan)}) for (c, q), row in panel.items()}


# ---------------------------------------------------------------- the channel in the frozen pipeline

def position(m) -> int:
    """Column of the GDP channel: after the frozen features, before the three flags."""
    return len(m.RATES + m.STRUCTURE + m.FLOWS)


@contextlib.contextmanager
def channel(ns, series_: dict | None, lag: int = 0):
    """While active, the pipeline reads GDP growth: `mixed.load` adds it to every panel row, `mixed.samples` appends
    it to the full feature list, and the Shapley groups gain "GDP growth" as the tenth (so the regime flags keep
    their columns). With `series_` None nothing changes."""
    if series_ is None:
        yield
        return
    m, ph = ns.m, ns.ph
    saved = m.load, m.samples, ph.FEATURES, ph.GROUPS, ph.NAMES
    load, samples = m.load, m.samples
    full = m.RATES + m.STRUCTURE + m.FLOWS

    m.load = lambda: augment(load(), series_, lag, m.CUTOFF)
    m.samples = lambda panel, features: samples(panel, features + (FEATURE,) if features == full else features)
    ph.FEATURES = full + (FEATURE,)
    ph.GROUPS = dict(saved[3], **{GROUP: (FEATURE,)})
    ph.NAMES = list(ph.GROUPS)
    try:
        yield
    finally:
        m.load, m.samples, ph.FEATURES, ph.GROUPS, ph.NAMES = saved


def local_linear(m, d: dict, tr, ev):
    """`mixed.local_linear` plus the standardized GDP channel over the same four lags; missing values enter as 0.
    Reported apart (E23): the comparator of record keeps its design. Call it while `channel` is not patching
    `mixed.local_linear`."""
    g = position(m)
    out = np.full((len(ev), len(m.H)), np.nan)
    for c in set(d["country"][ev]):
        own = tr[d["country"][tr] == c]
        rows = ev[d["country"][ev] == c]
        if len(own) < 12:
            continue
        stats = m.fit_stats(d, own)

        def F(idx):
            z = m.design(d, idx, stats)[0]
            return np.concatenate([np.ones((len(idx), 1)), z[:, -LL_LAGS:, 0], d["season"][idx][:, 1:],
                                   z[:, -LL_LAGS:, g]], 1)
        A = F(own)
        W = np.full((A.shape[1], len(m.H)), np.nan)
        for j in range(len(m.H)):
            ok = ~np.isnan(d["y"][own, j])
            if ok.sum() < 8:
                continue
            pen = np.sqrt(1e-2 * ok.sum()) * np.diag(np.r_[0, np.ones(A.shape[1] - 1)])
            W[:, j] = np.linalg.lstsq(np.vstack([A[ok], pen]), np.r_[d["y"][own][ok, j], np.zeros(len(pen))],
                                      rcond=None)[0]
        out[np.searchsorted(ev, rows)] = F(rows) @ W
    return out
