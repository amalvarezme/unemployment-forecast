"""Invariants of E16, the exploratory whole-trajectory readings of the held-out forecasts (Unemployment_Forecast.trajectory).

The report is exercised on synthetic fixtures only: the refits it reads are not run by the test suite.
"""
import csv
import json
import math
import zlib

import numpy as np
import pytest

from Unemployment_Forecast import heldout as H
from Unemployment_Forecast import trajectory as T


@pytest.fixture(autouse=True)
def float32_default():
    """The development pipeline trains in float32; other suites of this repository switch torch to float64."""
    import torch
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    yield
    torch.set_default_dtype(before)


# ---------------------------------------------------------------- synthetic fixture

COUNTRIES = ("AUT", "FIN", "SVN", "SRB", "MNE", "COL", "CHL", "DOM")


def outcome(c, q):
    i = COUNTRIES.index(c)
    return 5 + 0.5 * i + 0.4 * math.sin(q * math.pi / 2 + i) + 0.01 * (q - 8000)


def noise(*key, sd=0.2):
    return float(np.random.default_rng(zlib.crc32(repr(key).encode())).normal(0, sd))


def ev_origins(year):
    return range(4 * year - 4, 4 * year + 3)                 # every origin with a target dated in `year`


def hybrid_npz(path, year, outcome_key, all_horizons):
    keys, ys, preds = [], [], {T.hybrid_key(s): [] for s in T.SEEDS}
    for c in COUNTRIES:
        for o in ev_origins(year):
            keys.append(f"{c}|{o}")
            ys.append([outcome(c, o + h) if o + h < H.WINDOW[1] and (all_horizons or (o + h) // 4 == year) else np.nan
                       for h in (1, 2, 3, 4)])
            for s in T.SEEDS:
                preds[T.hybrid_key(s)].append([outcome(c, o + h) + noise("hyb", c, o, h, year) + noise(s, c, o, h, sd=.05)
                                               for h in (1, 2, 3, 4)])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, __keys__=np.array(keys), **{outcome_key: np.array(ys)},
                        **{k: np.array(v) for k, v in preds.items()})
    return keys, preds


def build(tmp, lstnet_admitted=True, dev=True):
    """Held-out run files, development refits and held-out refits for eight real economies."""
    for y in H.FOLDS:
        keys, preds = hybrid_npz(tmp / "runs" / str(y) / "unrounded.npz", y, "__y__", False)
        rows = []
        for i, key in enumerate(keys):
            c, o = key.split("|")
            o = int(o)
            for h in (1, 2, 3, 4):
                if (o + h) // 4 == y and o + h < H.WINDOW[1]:
                    rows += [dict(model="final", seed=s, country=c, origin=o, h=h, y=round(outcome(c, o + h), 4),
                                  pred=round(preds[T.hybrid_key(s)][i][h - 1], 4)) for s in T.SEEDS]
        H.write_csv(tmp / "runs" / str(y) / "predictions.csv", rows)
        out = tmp / "e16" / "refits" / "heldout" / str(y)
        out.mkdir(parents=True)
        rows = []
        for c in COUNTRIES:
            for o in ev_origins(y):
                for h in (1, 2, 3, 4):
                    if o + h >= H.WINDOW[1]:
                        continue
                    for model in T.COMPARATORS:
                        for s in (T.SEEDS if model == T.LSTNET else (0,)):
                            rows.append(dict(fold=y, model=model, seed=s, country=c, origin=o, h=h,
                                             y=round(outcome(c, o + h), 4),
                                             pred=round(outcome(c, o + h) + noise(model, c, o, h, sd=.4), 4)))
        H.write_csv(out / "comparators.csv", rows)
        ok = dict(shared_cells=10, missing_cells=0, largest_deviation=0.0, admitted=True)
        models = {m: dict(ok) for m in T.COMPARATORS}
        if not lstnet_admitted:
            models[T.LSTNET] = dict(shared_cells=10, missing_cells=0, largest_deviation=0.02, admitted=False)
        (out / "reproduction.json").write_text(json.dumps(dict(refit="heldout", fold=y, models=models,
                                                               admitted=all(v["admitted"] for v in models.values()))))
    if dev:
        for y in T.DEV_FOLDS:
            out = tmp / "e16" / "refits" / "dev" / str(y)
            hybrid_npz(out / "unrounded.npz", y, "__y_all__", True)
            (out / "reproduction.json").write_text(json.dumps(dict(
                refit="dev", fold=y, admitted=True, models={"hybrid (data start)": dict(
                    shared_cells=10, missing_cells=0, largest_deviation=0.0, admitted=True)})))


def fake_intervals():
    return {(c, o, h): (outcome(c, o + h) - 0.6, outcome(c, o + h) + 0.6, round(outcome(c, o + h), 4))
            for c in COUNTRIES for o in range(H.WINDOW[0] - 4, H.WINDOW[1]) for h in (1, 2, 3, 4)
            if H.WINDOW[0] <= o + h < H.WINDOW[1]}


@pytest.fixture
def fixture_results(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "RESULTS", tmp_path)
    monkeypatch.setattr(T, "per_horizon_intervals", fake_intervals)
    return tmp_path


def trajectory(c, o, f=None, y=None):
    return dict(country=c, origin=o, fold=T.fold_of(o), group=T.group_of(c),
                f=np.array(f if f is not None else [5.0] * 4), y=np.array(y if y is not None else [5.0] * 4))


# ---------------------------------------------------------------- invariants

def test_heldout_h1_equals_stored_cell(fixture_results):
    """On the stored held-out run: every stored E10 h1 cell (seed-mean of predictions.csv) has a trajectory whose h1
    equals it within the 4-decimal rounding of the stored seed forecasts; a perturbed path is caught."""
    build(fixture_results)
    paths, _ = T.npz_trajectories(T.heldout_files())
    dev, n = T.h1_deviation(paths)
    assert n == len(COUNTRIES) * 12 and dev <= T.H1_TOLERANCE
    key = next(iter(paths))
    paths[key] = paths[key] + np.array([0.01, 0, 0, 0])
    assert T.h1_deviation(paths)[0] > T.H1_TOLERANCE
    del paths[key]
    with pytest.raises(SystemExit, match="E16_H1_MISSING"):
        T.h1_deviation(paths)


def test_heldout_h1_equals_stored_cell_on_the_stored_run():
    real = T.heldout_files()
    if not all(f.exists() for f in real.values()):
        pytest.skip("the held-out run is not on disk")
    paths, outcomes = T.npz_trajectories(real)
    dev, n = T.h1_deviation(paths)
    assert n > 0 and dev <= T.H1_TOLERANCE
    assert all(H.WINDOW[0] <= o + h < H.WINDOW[1] for (_, o, h) in outcomes)


def test_one_fitted_model_per_trajectory(tmp_path):
    """Origin o is forecast for every horizon by the fold model of year (o + 1) // 4 (quarter index 4 * year +
    quarter - 1), even when another fold's file holds the same origin."""
    assert T.fold_of(4 * 2023 - 1) == 2023                    # 2022 Q4: first target 2023 Q1
    assert T.fold_of(4 * 2023 + 2) == 2023                    # 2023 Q3: first target 2023 Q4
    assert T.fold_of(4 * 2023 + 3) == 2024                    # 2023 Q4: first target 2024 Q1
    files = {}
    for y, value in ((2023, 1.0), (2024, 2.0)):
        keys = np.array([f"AUT|{o}" for o in (4 * 2023 + 2, 4 * 2023 + 3)])
        arr = np.full((2, 4), value)
        files[y] = tmp_path / f"{y}.npz"
        np.savez(files[y], __keys__=keys, __y__=np.full((2, 4), np.nan), **{T.hybrid_key(s): arr for s in T.SEEDS})
    paths, _ = T.npz_trajectories(files)
    assert paths[("AUT", 4 * 2023 + 2)].tolist() == [1.0] * 4
    assert paths[("AUT", 4 * 2023 + 3)].tolist() == [2.0] * 4


def test_scale_and_quantile_sets_disjoint():
    """The TR4 scale (trajectories of development folds 2012-2016) and every held-out fold's calibration set
    (four targets dated 2017 Q1 to the end of year Y - 1) share no trajectory."""
    pool = [trajectory("AUT", o) for o in range(4 * 2011 + 3, 4 * 2025 + 3)]
    scale = T.scale_set(pool)
    assert scale and all(2012 <= t["fold"] <= 2016 for t in scale)
    for y in H.FOLDS:
        cal = T.calibration_set(pool, y)
        assert cal
        assert not {t["origin"] for t in scale} & {t["origin"] for t in cal}
        assert all(t["origin"] + 1 >= 4 * 2017 and t["origin"] + 4 <= 4 * y - 1 for t in cal)
        assert not [t for t in cal if T.in_window(t["origin"]) and t["fold"] == y]


def test_refit_outside_tolerance_not_admitted():
    """Reproduction rule: a refit whose shared cells differ by more than 0.001 pp, or that misses a stored cell,
    is not admitted, and its largest deviation is reported."""
    stored = {("m", 0, "AUT", 8091, h): 5.0 + h for h in (1, 2, 3, 4)}
    ours = dict(stored)
    assert T.compare_cells(ours, stored)["admitted"]
    ours[("m", 0, "AUT", 8091, 2)] += 0.0009
    assert T.compare_cells(ours, stored)["admitted"]
    ours[("m", 0, "AUT", 8091, 3)] += 0.0011
    r = T.compare_cells(ours, stored)
    assert not r["admitted"] and r["largest_deviation"] == pytest.approx(0.0011) and r["shared_cells"] == 4
    ours = {k: v for k, v in stored.items() if k[-1] != 4}
    assert T.compare_cells(ours, stored)["missing_cells"] == 1 and not T.compare_cells(ours, stored)["admitted"]
    ours = {**stored, ("m", 0, "AUT", 8091, 1): float("nan")}
    assert not T.compare_cells(ours, stored)["admitted"]


def test_scored_targets_inside_test_window():
    """A scored trajectory has all four targets inside 2023 Q1 - 2025 Q4."""
    pool = [trajectory("AUT", o) for o in range(4 * 2022, 4 * 2026)]
    kept = T.scored(pool)
    assert {t["origin"] for t in kept} == set(range(4 * 2023 - 1, 4 * 2025))   # 2022 Q4 .. 2024 Q4
    for t in kept:
        assert all(H.WINDOW[0] <= t["origin"] + h < H.WINDOW[1] for h in (1, 2, 3, 4))


def test_simultaneous_band_covers_at_conformal_quantile():
    """The band of the max-normalized score uses the ceil((n + 1)(1 - alpha))-th smallest calibration score: it covers
    exactly the calibration trajectories at or below that score; the Bonferroni band at alpha/4 is unbounded under 39
    calibration trajectories."""
    rng = np.random.default_rng(0)
    scale = {g: np.array([0.5, 0.6, 0.7, 0.8]) for g in T.E16_GROUPS}
    for n in (19, 20, 50):
        cal = [trajectory("AUT", 8000 + i, f=[5.0] * 4, y=list(5 + rng.normal(0, .5, 4))) for i in range(n)]
        s = sorted(T.score(t, scale) for t in cal)
        q = T.conformal_quantile(s, 0.1)
        k = math.ceil((n + 1) * 0.9)
        assert q == s[k - 1]
        covered = sum(T.covers(t, *T.band(t, q, scale)) for t in cal)
        assert covered == k and covered / n >= 0.9
    assert math.isinf(T.conformal_quantile(list(range(38)), 0.1 / 4))
    assert math.isfinite(T.conformal_quantile(list(range(39)), 0.1 / 4))
    assert math.isinf(T.conformal_quantile([], 0.1))
    cal = [trajectory("SRB", 8000 + i, y=[5.1] * 4) for i in range(30)]
    q = T.quantiles(cal, scale)
    assert q["Balkans"]["n"] == 30 and not q["Balkans"]["pooled"]
    assert all(math.isinf(x) for x in q["Balkans"]["bonferroni"])
    assert q["Europe"]["pooled"] and q["Europe"]["n"] == 0


# ---------------------------------------------------------------- the capture and the report

@pytest.fixture(scope="module")
def heldout_pipeline():
    ns = H.pipeline(H.WINDOW[1])
    d = ns.sz.prepare()
    yield ns, d
    ns.m.CUTOFF = H.DEV_CUTOFF


def test_all_horizons_changes_no_written_cell(heldout_pipeline):
    """The seasonal script's ridges written with every horizon exposed: the in-year cells are the ones written without
    the capture, the other horizons are added, and the patched names are restored."""
    ns, d = heldout_pipeline
    labels, local_linear = ns.sz.labels, ns.m.local_linear
    arms, ns.sz.ARMS = ns.sz.ARMS, ()
    try:
        plain = ns.sz.evaluate(d, 2016)
        with T.AllHorizons(ns, 2016):
            wide = ns.sz.evaluate(d, 2016)
    finally:
        ns.sz.ARMS = arms
    assert ns.sz.labels is labels and ns.m.local_linear is local_linear
    key = lambda r: (r["model"], r["country"], r["origin"], r["h"])
    w = {key(r): r for r in wide}
    assert all(w[key(r)] == r for r in plain)
    assert len(wide) > len(plain)
    assert {r["origin"] for r in wide} == {r["origin"] for r in plain}


def test_report_refuses_without_refits(fixture_results):
    build(fixture_results, dev=False)
    with pytest.raises(SystemExit, match="E16_REFITS_MISSING: no reproduction record for dev 2012"):
        T.report()


def test_report_writes_tables_rows_and_figures(fixture_results):
    build(fixture_results)
    verdicts = T.report()
    rows = json.loads((fixture_results / "significance-e16.json").read_text())
    coverage = [r for r in rows if r["hypothesis"] in ("TR3", "TR4")]
    slugs = [g.lower().replace(" ", "-") for g in T.E16_GROUPS]
    assert [r["comparison"] for r in coverage] == ([f"E16-TR3-coverage-{g}" for g in slugs] +
                                                   [f"E16-TR4-coverage-{g}" for g in slugs])
    for r in coverage:
        assert r["p_value"] is None and r["correction"] == "none (deterministic)" and r["experiment"] == "E16"
        assert r["ci_low"] <= r["statistic"] <= r["ci_high"]
    rows = [r for r in rows if r["hypothesis"] in ("TR1", "TR2")]
    names = [r["comparison"] for r in rows]
    assert names == ["E16-TR1-lstnet", "E16-TR1-local-linear", "E16-TR1-ridge-country", "E16-TR1-ridge-seasonal",
                     "E16-TR1-seasonal-naive", "E16-TR1-persistence", "E16-TR2-lstnet", "E16-TR2-local-linear",
                     "E16-TR2-ridge-country", "E16-TR2-ridge-seasonal"]
    for r in rows:
        assert r["test"] == "paired bootstrap, quarter and economy"
        assert r["correction"] == "Benjamini–Hochberg (exploratory family)"
        assert r["experiment"] == "E16" and r["hypothesis"] in ("TR1", "TR2")
        assert r["n"] == len(COUNTRIES) * 9 and r["p_adjusted"] >= r["p_value"] and "mae_ratio" in r
        assert {"comparison", "test", "statistic", "p_value", "p_adjusted", "correction", "effect_size",
                "effect_size_name", "ci_low", "ci_high", "n", "alpha"} <= set(r)
    assert rows[0]["statistic"] < 0                         # the fixture's hybrid errs less than its comparators
    e16 = fixture_results / "e16"
    for name in ("e16-contrasts", "e16-coverage", "e16-refits", "e16-significance"):
        assert (e16 / "tables" / f"{name}.md").exists() and (e16 / "tables" / f"{name}.csv").exists()
    for name in ("e16-trajectories", "e16-coverage"):             # the paths v11 declares, as E10 writes them
        assert (fixture_results / "figures" / f"{name}.pdf").exists()
        assert (fixture_results / "illustrative" / f"{name}.png").exists()
        assert (fixture_results / "illustrative" / f"{name}.json").exists()
    assert not (e16 / "figures").exists() and not (e16 / "illustrative").exists()
    ex = json.loads((fixture_results / "illustrative" / "e16-trajectories.json").read_text())
    assert set(ex) == set(H.EXAMPLES.values()) and all(v["origin"] == "2023Q4" for v in ex.values())
    summary = json.loads((e16 / "summary.json").read_text())
    assert summary["trajectories"] == len(COUNTRIES) * 9 and set(summary["groups"]) == set(T.E16_GROUPS)
    assert verdicts["TR4"] in ("supported", "partially_supported", "not_supported", "inconclusive")
    assert summary["protocol"].endswith("-v11.md")
    for g in T.E16_GROUPS:
        # the fake per-horizon intervals hold every outcome as built; centred on the forecast they need not
        assert summary["groups"][g]["tr3_as_built"]["coverage"] == 1.0
        assert 0.0 <= summary["groups"][g]["tr3"]["coverage"] <= 1.0
        assert summary["groups"][g]["economies"] == len({c for c in COUNTRIES if T.group_of(c) == g})
        assert summary["groups"][g]["tr4"]["status"] in ("inside", "outside", "undecided")
    coverage = open(e16 / "tables" / "e16-coverage.md").read()
    assert "| Group | Economies | Trajectories | Calibration trajectories | Joint coverage, per-horizon intervals | " \
           "Joint coverage, per-horizon intervals as built |" in coverage
    refits = list(csv.DictReader(open(e16 / "tables" / "e16-refits.csv")))
    assert [r["refit"] for r in refits] == ["Hybrid, development folds", "Pooled LSTNet, held-out folds",
                                            "Closed-form comparators"]
    assert all(r["admitted"] == "yes" for r in refits)


def test_report_reads_an_excluded_refit_as_inconclusive(fixture_results):
    build(fixture_results, lstnet_admitted=False)
    verdicts = T.report()
    assert verdicts["E16-TR1-lstnet"] == T.EXCLUDED and verdicts["E16-TR2-lstnet"] == T.EXCLUDED
    rows = {r["comparison"]: r for r in json.loads((fixture_results / "significance-e16.json").read_text())}
    assert rows["E16-TR1-lstnet"]["p_value"] is None and rows["E16-TR1-local-linear"]["p_value"] is not None
    refits = {r["refit"]: r for r in csv.DictReader(open(fixture_results / "e16" / "tables" / "e16-refits.csv"))}
    assert refits["Pooled LSTNet, held-out folds"]["admitted"].startswith("no")


def test_contrast_verdict_order():
    r = dict(mean=-0.1)
    assert T.contrast_verdict(r, 0.01, 0.02, False) == "supported"
    assert T.contrast_verdict(r, 0.01, 0.2, False) == "partially_supported"
    assert T.contrast_verdict(dict(mean=0.1), 0.6, 0.7, False) == "not_supported"
    assert T.contrast_verdict(r, 0.3, 0.2, False) == "inconclusive"
    assert T.contrast_verdict(r, 0.01, 0.01, True) == T.EXCLUDED
    assert T.tr3_verdict(0.7, 0.85) == "supported" and T.tr3_verdict(0.9, 0.99) == "not_supported"
    assert T.tr3_verdict(0.8, 0.95) == "inconclusive"
    inside, outside, spans = "inside", "outside", "undecided"
    assert T.tr4_group_status(0.86, 0.94) == inside and T.tr4_group_status(0.70, 0.84) == outside
    assert T.tr4_group_status(0.96, 0.99) == outside
    assert T.tr4_group_status(0.80, 0.90) == spans and T.tr4_group_status(0.90, 0.97) == spans
    assert T.tr4_verdict([inside] * 3, False) == "supported"
    assert T.tr4_verdict([inside, inside, outside], False) == "partially_supported"
    assert T.tr4_verdict([inside, outside, outside], False) == "not_supported"
    assert T.tr4_verdict([inside, inside, spans], False) == "inconclusive"
    assert T.tr4_verdict([inside, spans, outside], False) == "inconclusive"
    # two groups surely outside: the undecided group cannot lift the count above one
    assert T.tr4_verdict([spans, outside, outside], False) == "not_supported"
    assert T.tr4_verdict([inside] * 3, True) == T.EXCLUDED


def test_tr3_centres_the_e11_half_width_on_the_trajectory():
    t = dict(country="AAA", origin=4 * 2023, f=np.array([0.0, 0.1, 0.2, 0.3]), y=np.array([0.05, 0.1, 0.25, 0.3]))
    # E11 cells centred on another fold's forecast (+1 pp): half-width 0.2, so the outcomes fall outside as built
    iv = {("AAA", 4 * 2023, h): (t["f"][h - 1] + 1 - 0.2, t["f"][h - 1] + 1 + 0.2, t["y"][h - 1]) for h in (1, 2, 3, 4)}
    assert T.tr3_hit(t, iv) is True
    assert T.tr3_hit(t, iv, centred=False) is False
    assert T.tr3_hit(dict(t, country="BBB"), iv) is None


def test_a_crashed_refit_leaves_no_folder(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("crash")
    monkeypatch.setattr(T, "pipeline", boom)
    for refit in (T.refit_dev, T.refit_heldout):
        out = tmp_path / refit.__name__ / "2016"
        with pytest.raises(RuntimeError):
            refit(2016, out)
        assert not out.exists() and not list(out.parent.glob("*"))


def test_summary_verdicts_use_the_discussion_vocabulary():
    assert T.discussion_verdict(T.EXCLUDED) == "inconclusive"
    assert T.discussion_verdict("partially_supported") == "partially_supported"
