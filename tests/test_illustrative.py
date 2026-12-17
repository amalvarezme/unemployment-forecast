"""v04's declared illustrative artefacts: raw material recorded by the run, and the figures drawn from it."""

import json

import numpy as np
import pytest

from fixtures import write_source
from test_monthly import toy_context, toy_series
from Unemployment_Forecast import monthly
from Unemployment_Forecast_Benchmark import fixtures
from Unemployment_Forecast_Full import e5, e6, e7, e8, e9, figures

TINY = dict(label="full", stride=3, seeds=(801, 802), national_seeds=(801, 802), epochs=2, reps=60, per_seed=1)


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    root = tmp_path_factory.mktemp("illustrative")
    source = root / "cells.csv.gz"
    write_source(source)
    patch = pytest.MonkeyPatch()
    patch.setattr(monthly, "series", lambda raw=None: toy_series())
    patch.setattr(monthly, "quarterly_context", lambda root=None, country="COL": toy_context())
    e5.run(root / "e5", TINY, source=source)
    e6.run(root / "e6", TINY, source=source)
    e7.run(root / "e7", TINY, source=source, power_trials=2, power_reps=30)
    e8.run(root / "e8", TINY, source=source, power_trials=2, power_reps=30)
    e9.run(root / "e9", TINY, power_trials=2, power_reps=30)
    patch.undo()
    return root


def test_e5_envelope_shows_the_interior_optimizer(results):
    rows = json.loads((results / "e5/illustrative/envelopes.json").read_text())
    interior = rows[0]
    assert interior["case"] == "interior_total" and len(rows) == 2
    assert np.nanmax(interior["high"]) == pytest.approx(interior["sharp"][1], abs=1e-6)
    assert interior["total_range"][0] < interior["upper_optimizer"] < interior["total_range"][1]
    assert interior["endpoint_total"][1] < interior["sharp"][1]


def test_e6_records_nested_disclosures_terms_and_the_interior_fixture(results):
    data = json.loads((results / "e6/illustrative/disclosures.json").read_text())
    assert {(f["encoder"], f["seed"]) for f in data["fits"]} == {(e, s) for e in ("gru", "attention") for s in (801, 802)}
    case = data["fits"][0]["cases"][0]
    assert case["label"] == "first eligible" and {"skew_gain", "dissipation"} <= set(case["terms"])
    assert case["full"]["cycle"] is not None and len(case["curve"]["k"]) == len(case["curve"]["response"])
    assert max(data["interior_extremum"]["response"]) == pytest.approx(1.0, abs=1e-3)


def test_neural_illustrations_keep_every_seed_path(results):
    pairs = json.loads((results / "e7/illustrative/pairs.json").read_text())
    window = json.loads((results / "e8/illustrative/window.json").read_text())
    for rows in (pairs, window):
        assert {(r["encoder"], r["seed"]) for r in rows} == {(e, s) for e in ("gru", "attention") for s in (801, 802)}
    assert {"Free", "Nonlinear post", "Immutable U", "Published v4", "Exact training"} <= set(window[0]["variants"])
    origins = json.loads((results / "e9/illustrative/origins.json").read_text())
    assert origins["first_origin"]["forecasts"]["Free network"]


def test_figure_plan_names_every_declared_artefact(results):
    plan = figures.plan(results)
    assert {p["figure"] for p in plan} >= {"e5-envelope-interior_total", "e6-disclosure-gru-801", "e7-pair-gru",
                                           "e8-window-gru", "e8-loss-terms", "e9-origin-first", "e7-loss-terms"}
    assert all((results / p["source"]).is_file() for p in plan)


def test_figures_draw_with_the_kit_or_say_what_is_missing(results, tmp_path):
    try:
        import matplotlib  # noqa: F401
    except ModuleNotFoundError:
        with pytest.raises(RuntimeError, match="matplotlib"):
            figures.draw(results, tmp_path)
        return
    written = figures.draw(results, tmp_path)
    assert written and all(p.suffix == ".pdf" and p.is_file() for p in written)


def test_figures_extra_pins_the_installed_matplotlib():
    import tomllib
    from importlib.metadata import PackageNotFoundError, version
    from pathlib import Path

    extra = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    pins = extra["project"]["optional-dependencies"]["figures"]
    assert len(pins) == 1 and pins[0].startswith("matplotlib==")
    try:
        assert pins[0] == f"matplotlib=={version('matplotlib')}"
    except PackageNotFoundError:
        pytest.skip("matplotlib is not installed in this interpreter")


def test_linked_examples_match_the_real_and_toy_masks_across_all_fits(results):
    pairs = json.loads((results / "e7/illustrative/pairs.json").read_text())
    windows = json.loads((results / "e8/illustrative/window.json").read_text())
    for row in pairs:
        pair = row["earliest_pair"]
        assert {"Predecessor", "Observable OLS", "Proposed"} <= pair["forecasts"].keys()
    common = {(r["country"], r["quarter"], r["mask"]) for r in windows + [p["earliest_pair"] for p in pairs]}
    assert len(common) == 1
    for row in pairs + windows:
        toy = row["witness"]
        assert toy["mask"] == (~np.eye(3, dtype=bool)).tolist()
        assert toy["cycle"] == pytest.approx(100 * 10 / 900)
        assert "Observable OLS" in toy["forecasts"]


def test_linked_sensitivities_are_descriptive_and_separate_from_primary(results):
    for step, minimum in (("e7", {"Predecessor", "Proposed"}), ("e8", {"Free", "Published v4"})):
        rows = json.loads((results / step / "tables/sensitivities.json").read_text())
        for encoder in ("gru", "attention"):
            for variant in ("distinct-template", "zero-tolerance", "double-tolerance"):
                selected = [r for r in rows if r["encoder"] == encoder and r["sensitivity"] == variant]
                assert minimum <= {r["arm"] for r in selected}
                assert all(np.isfinite(r["U_MAE"]) for r in selected)
                if step == "e7":
                    assert all("matched" in r for r in selected)


def test_nested_figures_cover_the_disclosure_envelopes_and_dynamics(results):
    plan = {r["figure"] for r in figures.plan(results)}
    assert {"e6-cycle-gru-801", "e6-response-gru-801", "e6-terms-gru-801"} <= plan


def test_jury_witness_links_the_nested_diagram_to_the_projection(results):
    nested = json.loads((results / "e6/illustrative/disclosures.json").read_text())
    projection = json.loads((results / "e8/illustrative/window.json").read_text())
    for fit, row in zip(nested["fits"], projection, strict=True):
        witness = next(c for c in fit["cases"] if c["label"] == "jury witness")
        assert witness["full"]["cycle"] == row["witness"]["cycle"]
        assert witness["masked"]["cycle"] == row["witness"]["cycle_bounds"]


@pytest.mark.parametrize("same_month", [True, False])
def test_e9_draws_one_labelled_example_per_distinct_month(tmp_path, same_month):
    source = tmp_path / "e9/illustrative/origins.json"
    source.parent.mkdir(parents=True)
    origin = dict(month="2024-01", history=[{"rates": [60, 54, 10]}], reference=[60, 54, 10],
                  forecasts={"Free network": [60, 54, 10]})
    later = origin if same_month else dict(origin, month="2025-01")
    source.write_text(json.dumps(dict(first_origin=origin, first_post_break_origin=later)))
    plan = figures.plan(tmp_path)
    assert [item["figure"] for item in plan] == (["e9-origin-first"] if same_month else
                                                 ["e9-origin-first", "e9-origin-post-break"])
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure
    from Unemployment_Forecast_Benchmark import ps_figures

    for item in plan:
        ax = Figure().subplots()
        figures._draw(ax, item, tmp_path, ps_figures)
        label = ax.get_xlabel()
        assert ("First evaluation origin" in label) == (item["key"] == "first_origin")
        assert ("First eligible post-break origin" in label) == (same_month or item["key"] == "first_post_break_origin")


def _render(results, item):
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure
    from Unemployment_Forecast_Benchmark import ps_figures

    fig = Figure()
    figures._draw(fig.subplots(), item, results, ps_figures)
    return fig.axes


def test_linked_forecast_panels_use_paired_seeds_history_controls_and_targets(results):
    items = {item["figure"]: item for item in figures.plan(results)}
    for name in ("e7-pair-forecast-gru", "e8-window-forecast-gru"):
        axes = _render(results, items[name])
        labels = [line.get_label() for ax in axes for line in ax.lines]
        assert {"801", "802", "Seed range", "Target"} <= set(labels)
        assert axes[0].get_ylabel() == "History (%)"
        ticks = [tick.get_text() for ax in axes for tick in ax.get_yticklabels()]
        assert "Observable OLS" in ticks
        if name.startswith("e7"):
            assert {"Proposed", "Predecessor"} <= set(ticks)
            assert {"Partial U (%)", "Complete U (%)"} <= {ax.get_xlabel() for ax in axes}
        else:
            assert {"Free", "Published v4", "Exact training", "Previous same quarter"} <= set(ticks)
    assert any("Cycle" in ax.get_xlabel() for ax in _render(results, items["e7-pair-gru"]))


def test_national_triplet_uses_seed_paths_not_a_mean_and_pairs_projection_displacements(tmp_path):
    source = tmp_path / "e9/illustrative/origins.json"
    source.parent.mkdir(parents=True)
    # Synthetic renderer fixture: deliberately different seed forecasts; no invented national observations.
    paths = {"Free network": [dict(seed=801, triplet=[60, 51, 9]), dict(seed=802, triplet=[63, 53, 12])],
             "Reconciled forecast": [dict(seed=802, triplet=[62, 54, 11]), dict(seed=801, triplet=[61, 52, 10])]}
    row = dict(month="test", history=[dict(rates=[60, 54, 10])], reference=[60, 54, 10],
               forecasts={"Regression": [59, 55, 11], "Free network": [61.5, 52, 10.5]}, seed_forecasts=paths)
    source.write_text(json.dumps(dict(first_origin=row, first_post_break_origin=row)))
    item, = figures.plan(tmp_path)
    axes = _render(tmp_path, item)
    labels = {a.get_xlabel(): a for a in axes}
    for rate in "PEU":
        assert f"{rate} (%)" in labels
    plotted = {line.get_label(): line.get_xdata() for line in labels["U (%)"].lines}
    assert 9 in plotted["801"] and 12 in plotted["802"]
    delta = {line.get_label(): line.get_xdata() for line in labels["ΔU (pp)"].lines}
    assert 1 in delta["801"] and -1 in delta["802"]
