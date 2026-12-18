"""Invariants of the v05 held-out evaluation (Unemployment_Forecast.heldout).

The label checks read only which cells hold a target (positions), never a held-out value: protocol v05 builds and
scores the 2023-2025 targets once, in the authorized run.
"""
import json
import random

import numpy as np
import pytest

from Unemployment_Forecast import heldout as H


@pytest.fixture(autouse=True)
def float32_default():
    """The development pipeline trains in float32; other suites of this repository switch torch to float64."""
    import torch
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    yield
    torch.set_default_dtype(before)


@pytest.fixture(scope="module")
def heldout_pipeline():
    ns = H.pipeline(H.WINDOW[1])
    d = ns.sz.prepare()
    yield ns, d
    ns.m.CUTOFF = H.DEV_CUTOFF


def test_targets_inside_test_window(heldout_pipeline):
    """Every target cell built under the v05 cutoff lies before 2026 Q1, and each held-out fold scores only its year."""
    ns, d = heldout_pipeline
    built = ~np.isnan(d["y"])
    for i, (_, o) in enumerate(d["keys"]):
        for j, h in enumerate(ns.m.H):
            if built[i, j]:
                assert o + h < H.WINDOW[1]
    for year in H.FOLDS:
        assert H.targets_in_window(ns, d, year)
    assert H.FOLDS == (2023, 2024, 2025) and H.WINDOW == (2023 * 4, 2026 * 4)


def test_development_cutoff_builds_no_heldout_target():
    """At the development cutoff (the timing probe's) no target at or after 2023 Q1 exists."""
    ns = H.pipeline(H.DEV_CUTOFF)
    d = ns.sz.prepare()
    for i, (_, o) in enumerate(d["keys"]):
        for j, h in enumerate(ns.m.H):
            if not np.isnan(d["y"][i, j]):
                assert o + h < H.DEV_CUTOFF


def test_model_code_matches_development():
    """The pipeline's model files hash to the code recorded by the last development run (the r25 freeze)."""
    check = H.check_model_code()
    assert check["ok"], check["differ"]
    assert set(check["files"]) == set(H.MODEL_FILES)


def test_shapley_efficiency_within_tolerance():
    """Exact group Shapley values sum to the full minus the empty coalition within 1e-6 per forecast (Ec. 7),
    and the Recorder that measures it leaves the attribution unchanged."""
    ns = H.pipeline(H.DEV_CUTOFF)
    d = ns.sz.prepare()
    s = ns.final.setup(d, 2016)
    net, _ = ns.arch.fit(d, s["tr"], s["y_tr"], None, None, s["stats"], 801, s["W"], 3, ns.final.ARM, init=True,
                         cw=s["cw"])
    net.eval()
    ev = s["ev"][:16]
    plain = ns.ph.shapley(net, d, ev, s["stats"])
    with H.Recorder(ns) as rec:
        phi, empty, full = ns.ph.shapley(net, d, ev, s["stats"])
    assert np.abs(phi.sum(1) + empty - full).max() <= H.EFFICIENCY_TOL
    assert rec.efficiency <= H.EFFICIENCY_TOL and rec.masking <= H.EFFICIENCY_TOL
    assert np.array_equal(phi, plain[0])
    assert ns.ph.shapley is rec._shapley and "penalty" not in vars(ns.arch.ArchNet)


def test_recorder_records_every_loss_term_without_changing_training():
    """Per-epoch Ec. 5 terms add up to the optimised total, and training with the Recorder matches training without."""
    ns = H.pipeline(H.DEV_CUTOFF)
    d = ns.sz.prepare()
    s = ns.final.setup(d, 2016)
    args = (d, s["tr"], s["y_tr"], None, None, s["stats"], 801, s["W"], 2, ns.final.ARM)
    plain, _ = ns.arch.fit(*args, init=True, cw=s["cw"])
    with H.Recorder(ns) as rec:
        seen, _ = ns.arch.fit(*args, init=True, cw=s["cw"])
    for a, b in zip(plain.state_dict().values(), seen.state_dict().values()):
        assert np.array_equal(a.numpy(), b.numpy())
    (fit,) = rec.fits
    assert fit["phase"] == "refit" and len(fit["epochs"]) == 2
    for e in fit["epochs"]:
        parts = e["squared_error"] + e["embedding"] + e["seasonal_deviation"] + e["group_pattern"]
        assert abs(parts - e["total"]) < 1e-6 and e["squared_error"] > 0


def fake_errors(seed, shift):
    rng = random.Random(seed)
    return {(c, o, h): abs(rng.gauss(1, .3)) + (shift if h == 3 else 0.)
            for c in ("AAA", "BBB", "CCC", "DDD") for o in range(8090, 8102) for h in (1, 2, 3, 4)}


def test_contrasts_have_both_bootstraps():
    """Seven confirmatory contrasts, each judged by the quarter and the economy bootstrap with its one-sided bound."""
    assert len(H.CONTRASTS) == 7 and len({c[0] for c in H.CONTRASTS}) == 7
    paired = H.paired_module()
    r = H.contrast(paired, fake_errors(1, -1.), fake_errors(2, 0.), 3)
    q = paired.draws(r["cells"], lambda k: k[1] + 3)
    assert r["quarter_upper"] == q[1899] and r["economy_upper"] < 0 and r["quarter_upper"] < 0
    rows = H.sig_rows("E10-H8-test-h3", "H8", "E10", r)
    assert [x["comparison"] for x in rows] == ["E10-H8-test-h3-quarter", "E10-H8-test-h3-economy"]
    keys = {"comparison", "test", "statistic", "p_value", "p_adjusted", "correction", "effect_size",
            "effect_size_name", "ci_low", "ci_high", "n", "alpha", "hypothesis", "experiment"}
    assert all(keys <= set(x) for x in rows)
    json.dumps(rows)


def test_h8_verdict_order():
    """v05 order: supported, not supported (a mean at or above zero), partially supported, inconclusive."""
    c = lambda mean, q, e: dict(mean=mean, quarter_upper=q, economy_upper=e)
    assert H.verdict_h8([c(-1, -.1, -.1)] * 7, True) == "supported"
    assert H.verdict_h8([c(-1, -.1, -.1)] * 6 + [c(0, .1, .1)], True) == "not_supported"
    assert H.verdict_h8([c(-1, -.1, .1)] * 6 + [c(-1, .1, -.1)], True) == "partially_supported"
    assert H.verdict_h8([c(-1, -.1, -.1)] * 6 + [c(-1, .1, .1)], True) == "inconclusive"
    assert H.verdict_h8([c(-1, -.1, -.1)] * 7, False) == "inconclusive"


def test_run_refuses_a_second_time(tmp_path, monkeypatch):
    """The held-out folds are built once and scored once."""
    monkeypatch.setattr(H, "RESULTS", tmp_path)
    (tmp_path / "runs" / "2023").mkdir(parents=True)
    with pytest.raises(SystemExit, match="HELDOUT_ALREADY_RUN"):
        H.run("test")


def test_development_fold_replays_identically():
    """The fold-2022 rerun under the v05 cutoff reproduces the development results (known differences named)."""
    rep = json.loads((H.RESULTS / "replay" / "2022" / "replay.json").read_text())
    assert rep["ok"]
    for name, same in rep["identical"].items():
        assert same or name in H.KNOWN_REPLAY_DIFFERENCES
    for name in ("rows.csv", "predictions final and zero start", "shapley", "LSTNet (pooled)", "pooled ridge",
                 "pooled ridge + country seasonal effects"):
        assert rep["identical"][name]
