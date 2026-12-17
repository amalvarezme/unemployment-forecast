"""The full product's remote stamp is the pilot package's own, imported rather than copied.

`Unemployment_Forecast.remote_stamp.write_shard(summary)` writes the `shard.json`
a remote smoke record reads (commit, sources digest, device) under the runner and
nothing anywhere else; the digest it records covers every `.py` under `src/`, so
the full run's shards carry the same evidence the pilot's would for the same tree.
"""
from Unemployment_Forecast.remote_stamp import (
    CLONE_COMMIT_ENV, HOST_LABEL_ENV, LIBRARIES, RUN_MODE_ENV, SHARD, THREAD_ENV, commit, cpu_model,
    device_record, gpu_model, host_label, library_versions, repository_root, runtime_record, sources_digest,
    stamped, thread_settings, write_shard,
)

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v04.md",
    # No experiment calls it: the full run is local, and only a remote smoke would.
    "sections": [],
    "experiments": [],
    "invariants": ["full_seal_is_the_pilot_seal"],
}

__all__ = ["CLONE_COMMIT_ENV", "HOST_LABEL_ENV", "LIBRARIES", "RUN_MODE_ENV", "SHARD", "THREAD_ENV", "commit",
           "cpu_model", "device_record", "gpu_model", "host_label", "library_versions", "repository_root",
           "runtime_record", "sources_digest", "stamped", "thread_settings", "write_shard"]
