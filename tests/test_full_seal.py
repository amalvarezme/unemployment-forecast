"""The full product stamps with the pilot's own seal instead of keeping a copy of it."""

import Unemployment_Forecast.remote_stamp as pilot_stamp
import Unemployment_Forecast.report_digest as pilot_digest
from Unemployment_Forecast_Full import remote_stamp, report_digest


def test_full_seal_is_the_pilot_seal():
    assert report_digest.stamp is pilot_digest.stamp
    assert report_digest.source_digest is pilot_digest.source_digest
    assert report_digest.MARKER == pilot_digest.MARKER
    assert report_digest.stamp().startswith(pilot_digest.MARKER + " ")
    assert report_digest.stamp() == pilot_digest.stamp()
    assert report_digest.__provenance__["invariants"] == ["full_seal_is_the_pilot_seal"]


def test_full_remote_stamp_is_the_pilot_remote_stamp():
    for name in ("write_shard", "stamped", "sources_digest", "commit", "device_record", "runtime_record",
                 "repository_root", "host_label"):
        assert getattr(remote_stamp, name) is getattr(pilot_stamp, name)
    assert remote_stamp.sources_digest() == pilot_stamp.sources_digest()
    assert remote_stamp.__provenance__["invariants"] == ["full_seal_is_the_pilot_seal"]
