"""E32: its gate, the stored refits, and the start contrast's sign."""
import json

import numpy as np
import pytest

from Unemployment_Forecast import heldout as H, matched as W


def test_nothing_runs_before_the_protocol(monkeypatch, tmp_path):
    monkeypatch.setattr(W, "PROTOCOL_FILE", tmp_path / "missing-v22.md")
    for call in (W.report, lambda: W.zero(2023), lambda: W.attribution(2023)):
        with pytest.raises(SystemExit, match="V22_GATE"):
            call()


def test_a_better_data_start_reads_negative(monkeypatch):
    y = {(c, o): np.arange(4.) for c in W.FIVE for o in range(4 * 2023 - 1, 4 * 2023 + 3)}
    pair = lambda shift: {k: (v + shift, v) for k, v in y.items()}
    monkeypatch.setattr(W, "starts", lambda year: {n: dict(data=pair(.1), zero=pair(.3)) for n in (W.PSANH, "network alone")})
    r = W.start_reading([2023])[W.PSANH]
    for view in ("h1, five", "path, all"):
        assert r[view]["mean"] == pytest.approx(-.2) and r[view]["economy"][1] < 0 and r[view]["better"] == 5


@pytest.mark.skipif(not (W.OUT / "summary.json").exists(), reason="E32 not run")
def test_the_report_uses_the_stored_refits():
    s = json.loads((W.OUT / "summary.json").read_text())["accuracy"]
    e30 = json.loads((H.RESULTS / "e30" / "summary.json").read_text())
    for v in ("h1", "path"):
        by = {t["forecaster"]: t for t in s[v]["tests"]}
        assert len(by) == 7 and s[v]["error"] == pytest.approx(e30[v]["error"])
        for m in ("LSTNet", "Ridge"):
            assert by[m]["error_b"] == pytest.approx(e30[v]["controls"][f"{m}, inner choice cut by the origin"]["error_b"])
