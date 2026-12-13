"""Records drive all figures. Rendering must not invoke a simulator or a fit."""
import json
from unittest.mock import patch

from Unemployment_Forecast_Benchmark import runner


def test_record_only_figures(tmp_path):
    from Unemployment_Forecast_Benchmark import figures
    root = tmp_path/"campaign"
    runner.run_e2(root, rehearsal=True)
    runner.run_e3(root, rehearsal=True)
    for path in (root/"e2/illustrative").glob("*.json"):
        example = json.loads(path.read_text())["example"]
        assert len(example["paths"]) == 6
        assert all(len(m["full"]) == 24 and len(m["empty"]) == 24 for m in example["paths"])
    runner.publish(root/"e1/history.json", [dict(model="ph", step=t, loss=1., loss_sd=.1,
        loss_data=1.2, loss_data_sd=.2, log_scale=-.2, log_scale_sd=.1) for t in (1, 2)])
    example = dict(track="four-Q", iso="COL", variant="price_check", origin="2018-Q4",
        cutoff="2018-Q4", prefix=[[9.,3.,1.],[10.,4.,2.]], forecasts=[
            dict(arm="ph", lead=h, target=9., forecast=9.2, member_min=8., member_max=10.)
            for h in (2, 3, 4)], ph_traces=[dict(seed=0, trace=[dict(step=h, energy=1.,
            forcing=.2, dissipation=.1, balance=1e-14) for h in (1, 2, 3, 4)])])
    runner.publish(root/"e1/illustrative/forecasts.json", [example])
    out = tmp_path/"plots"
    before = {p: p.read_bytes() for p in root.rglob("*.json")}
    with patch("Unemployment_Forecast.simulation.fit", side_effect=AssertionError):
        figures.render(root, out)
    assert all(p.read_bytes() == value for p, value in before.items())
    for stem in ("e1-forecast", "e1-loss", "e2-path", "e2-cases", "e2-signs", "e2-loss", "e3-risk", "e3-null", "e3-heatmap"):
        paths = list(out.glob(stem+"*.pdf"))
        assert paths and all(p.read_bytes().startswith(b"%PDF-") for p in paths)
