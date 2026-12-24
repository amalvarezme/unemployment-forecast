"""GDP growth input of E21-E25 (protocol v15), ported with its tests from datasets/gdp-pilot (arm B, C, D).

Synthetic panels only: no downloaded value and no target is read.
"""
import numpy as np
import pytest

from Unemployment_Forecast import gdp_input as G
from Unemployment_Forecast import heldout as H

CUTOFF = 2023 * 4


@pytest.fixture(scope="module")
def ns():
    ns = H.pipeline(H.DEV_CUTOFF)
    yield ns
    ns.m.CUTOFF = H.DEV_CUTOFF


def toy_panel(m, countries=("AUT", "COL"), start=2000 * 4, n=20, holes=()):
    base = dict.fromkeys(m.RATES + m.STRUCTURE + m.FLOWS, np.nan)
    return {(c, start + i): dict(base, une15=5. + .1 * i, brk=0) for c in countries for i in range(n)
            if (c, start + i) not in holes}


def test_four_quarter_log_growth_times_100():
    g = G.growth({8000: 100., 8001: 101., 8004: 110., 8005: 101.})
    assert sorted(g) == [8004, 8005]
    assert g[8004] == pytest.approx(100 * np.log(1.1)) and g[8005] == pytest.approx(0.)


def test_levels_at_or_after_the_cutoff_are_cut():
    assert list(G.cut({CUTOFF - 1: 1., CUTOFF: 2.}, CUTOFF)) == [CUTOFF - 1]


def jsonstat(s_adj, units, times, cells):
    cats = lambda names: {"category": {"index": {n: i for i, n in enumerate(names)}}}
    flat = {str((s_adj.index(a) * len(units) + units.index(u)) * len(times) + times.index(p)): v
            for (a, u, p), v in cells.items()}
    return dict(id=["s_adj", "unit", "time"], size=[len(s_adj), len(units), len(times)], value=flat,
                dimension=dict(s_adj=cats(s_adj), unit=cats(units), time=cats(times)))


def test_unadjusted_first_then_the_longest_unit():
    times = ["2022-Q3", "2022-Q4"]
    j = jsonstat(["NSA", "SCA"], ["CLV_I10", "CLV10_MNAC"], times,
                 {("NSA", "CLV_I10", "2022-Q4"): 1., ("NSA", "CLV10_MNAC", "2022-Q3"): 2.,
                  ("NSA", "CLV10_MNAC", "2022-Q4"): 3., ("SCA", "CLV_I10", "2022-Q3"): 9.})
    assert G.pick(j, CUTOFF) == ("NSA", "CLV10_MNAC", {2022 * 4 + 2: 2., 2022 * 4 + 3: 3.})
    assert G.pick(jsonstat(["NSA", "SCA"], ["CLV_I10"], times, {("SCA", "CLV_I10", "2022-Q4"): 4.}), CUTOFF)[0] == "SCA"
    assert G.pick(jsonstat(["NSA"], ["CLV_I10"], times, {}), CUTOFF) is None


@pytest.mark.parametrize("lag", [0, 1])
def test_window_ends_at_the_origin_or_one_quarter_before_it(ns, lag):
    panel = toy_panel(ns.m)
    series = {c: {q: float(q) for _, q in panel} for c in ("AUT", "COL")}       # a value is its own quarter
    d = samples_with(ns, panel, series, lag)
    x = d["x"][:, :, G.position(ns.m)]
    for (_, o), w in zip(d["keys"], x):
        assert (w[~np.isnan(w)] <= o - lag).all()
        if o - lag >= 2000 * 4:
            assert w[-1] == o - lag


def test_channel_restores_every_patched_name_and_adds_the_tenth_group(ns):
    before = (ns.m.load, ns.m.samples, ns.ph.FEATURES, ns.ph.GROUPS, ns.ph.NAMES)
    with G.channel(ns, {}):
        assert ns.ph.NAMES == before[4] + ["GDP growth"] and len(ns.ph.NAMES) == 10
        assert ns.ph.FEATURES[-1] == "gdp"
    assert (ns.m.load, ns.m.samples, ns.ph.FEATURES, ns.ph.GROUPS, ns.ph.NAMES) == before


def test_without_a_series_nothing_is_patched(ns):
    before = (ns.m.load, ns.m.samples, ns.ph.NAMES)
    with G.channel(ns, None):
        assert (ns.m.load, ns.m.samples, ns.ph.NAMES) == before


def samples_with(ns, panel, series, lag=0):
    """The pipeline's own samples of a synthetic panel, loaded through the patched `mixed.load`."""
    load, ns.m.load = ns.m.load, lambda: panel
    try:
        with G.channel(ns, series, lag):
            d = ns.m.samples(ns.m.load(), ns.m.RATES + ns.m.STRUCTURE + ns.m.FLOWS)
    finally:
        ns.m.load = load
    d["season0"] = np.array([o % 4 for _, o in d["keys"]])
    return d


def test_other_channels_are_unchanged_and_a_missing_series_is_masked(ns):
    panel = toy_panel(ns.m)
    a = ns.m.samples(panel, ns.m.RATES + ns.m.STRUCTURE + ns.m.FLOWS)
    d = samples_with(ns, panel, {"AUT": {q: 1. + q % 3 for _, q in panel}})
    g = G.position(ns.m)
    assert a["keys"] == d["keys"]
    np.testing.assert_array_equal(a["x"], np.delete(d["x"], g, axis=2))
    col = np.array([k for k, (c, _) in enumerate(d["keys"]) if c == "COL"])
    z, _ = ns.m.design(d, col, ns.m.fit_stats(d, np.arange(len(d["y"]))))
    assert np.isnan(d["x"][col, :, g]).all() and (z[:, :, g] == 0).all()
    assert (z[:, :, d["x"].shape[-1] + g] == 0).all()                             # its mask channel


def test_shapley_masks_gdp_alone_and_leaves_the_flags(ns):
    """The GDP group masks the value and its mask channel; the two regime flags move one column to the right."""
    panel = toy_panel(ns.m)
    series = {c: {q: float(q % 5) for _, q in panel} for c in ("AUT", "COL")}
    d = samples_with(ns, panel, series)
    ev = np.arange(len(d["y"]))
    seen = []

    class Net:
        def forward_all(self, z, *a):
            seen.append(z.numpy().copy())
            return ns.torch.zeros((len(z), 4))
    stats = ns.m.fit_stats(d, ev)
    with G.channel(ns, series):
        everything = set(range(10))
        ns.ph.coalition_value(Net(), d, ev, stats, everything)
        ns.ph.coalition_value(Net(), d, ev, stats, everything - {ns.ph.NAMES.index("GDP growth")})
    g, width = G.position(ns.m), d["x"].shape[-1]
    full, without = seen
    assert (without[:, :, g] == 0).all() and (without[:, :, width + g] == 0).all()
    other = [i for i in range(full.shape[-1]) if i not in (g, width + g)]
    np.testing.assert_array_equal(full[:, :, other], without[:, :, other])


def test_a_missing_quarter_never_enters_a_window_as_a_value(ns):
    """E21: an economy without 2026 Q2 has a masked row there, for unemployment and for GDP growth, and no sample
    at that origin."""
    hole = 2026 * 4 + 1
    panel = toy_panel(ns.m, countries=("AUT",), start=2024 * 4, n=11, holes={("AUT", hole)})
    cutoff, ns.m.CUTOFF = ns.m.CUTOFF, 2026 * 4 + 3
    try:
        d = samples_with(ns, panel, {"AUT": {q: 1. for q in range(2024 * 4, 2026 * 4 + 3)}})
    finally:
        ns.m.CUTOFF = cutoff
    assert ("AUT", hole) not in d["keys"]
    for (_, o), w, y in zip(d["keys"], d["x"], d["y"]):
        if o >= hole:
            assert np.isnan(w[hole - (o - ns.m.L + 1)]).all()
        for j, h in enumerate(ns.m.H):
            assert not (o + h == hole and np.isfinite(y[j]))


def test_augment_refuses_growth_at_or_after_the_cutoff():
    with pytest.raises(AssertionError):
        G.augment({}, {"AUT": {CUTOFF: 1.}}, 0, CUTOFF)


def test_placebo_is_a_fixed_derangement_of_the_pilot_economies():
    names = list("ABCDEFG")
    p = G.derangement(names, seed=0)
    assert sorted(p.values()) == names and all(k != v for k, v in p.items()) and p == G.derangement(names, seed=0)
    series = {c: {0: float(i)} for i, c in enumerate(G.SERIES_ECONOMIES)}
    placebo = G.placebo(series)
    assert sorted(placebo) == sorted(series) and all(placebo[c] != series[c] for c in series)
    with pytest.raises(SystemExit, match="GDP_ECONOMIES"):
        G.placebo({c: series[c] for c in G.SERIES_ECONOMIES[1:]})


def local_linear_data(ns, series):
    rng = np.random.default_rng(1)
    panel = toy_panel(ns.m, n=40)
    for k in panel:
        panel[k]["une15"] = float(rng.normal(6, 1))
    return samples_with(ns, panel, series)


def test_local_linear_reads_the_series_and_without_it_is_frozen(ns):
    rng = np.random.default_rng(2)
    series = {c: {2000 * 4 + i: float(rng.normal()) for i in range(40)} for c in ("AUT", "COL")}
    with_s, empty = local_linear_data(ns, series), local_linear_data(ns, {})
    n = len(with_s["y"])
    tr, ev = np.arange(n - 10), np.arange(n)
    a = G.local_linear(ns.m, with_s, tr, ev)
    np.testing.assert_allclose(G.local_linear(ns.m, empty, tr, ev), ns.m.local_linear(empty, tr, ev), atol=1e-9)
    assert np.nanmax(np.abs(a - ns.m.local_linear(with_s, tr, ev))) > 1e-4


def test_download_requests_stop_at_the_given_quarter():
    urls = [u for _, _, u in G.requests(2026 * 4 + 2)]
    assert len(urls) == 24 and all("2026-Q3" in u or "2026Q3" in u for u in urls)
    assert all("2022-Q4" in u or "2022Q4" in u for _, _, u in G.requests(CUTOFF - 1))


def test_levels_refuses_a_changed_raw_file(tmp_path):
    (tmp_path / "eurostat").mkdir()
    (tmp_path / "eurostat" / "AUT.json").write_text("{}")
    (tmp_path / "manifest.json").write_text('{"sources": [{"file": "eurostat/AUT.json", "provider": "eurostat", "sha256": "0"}]}')
    with pytest.raises(SystemExit, match="GDP_RAW_CHANGED"):
        G.levels(tmp_path, CUTOFF)
