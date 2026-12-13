"""Measure one full CPU fit per arm at each end-of-track window, without scores."""
from datetime import datetime, timezone
import time

from . import runner


def main():
    runner.torch.set_num_threads(1)
    runner.torch.use_deterministic_algorithms(True)
    widths, _ = runner.forecast.matched_widths()
    measurements = []
    for case in runner.windows(runner.PANEL):
        if case['origin'] != runner.CASES[case['track']][-1]:
            continue
        prefix = {k:case[k] for k in ("leads","raw","z","constant")}
        for arm, width in widths.items():
            start = time.perf_counter()
            runner.forecast.fit(arm, width, prefix, seed=0, steps=300)
            seconds = time.perf_counter()-start
            measurements.append(dict(host="local", device="cpu", arm=arm, unit="epoch",
                                     measuredAt=datetime.now(timezone.utc).isoformat(),
                                     track=case["track"], origin=case["origin"], seed=0,
                                     secondsPerUnit=seconds/300, unitsMeasured=300))
    scales = {name:dict(arms=3, folds=n, seeds=6, epochs=300)
              for name,n in [("poc",6),("full",545)]}
    runner.publish(runner.PRODUCT/"Results/timing.json",
                   dict(schema=1, scales=scales, measurements=measurements))


if __name__ == "__main__":
    main()
