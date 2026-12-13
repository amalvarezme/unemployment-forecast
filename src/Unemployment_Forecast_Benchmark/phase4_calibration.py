"""E4 chronological calibration on independent forecasting streams."""
from collections import defaultdict
import math
from statistics import mean, median

from Unemployment_Forecast import evaluation
from Unemployment_Forecast.data import ordinal


def _state(value, prior):
    if value == 0:
        return 'degenerate'
    if len(prior) < 20:
        return 'warmup'
    return 'high' if value > median(prior[-24:]) else 'low'


def _cells(stream, lead):
    cells = defaultdict(list)
    for i, row in enumerate(stream):
        now = ordinal(row['origin'])
        # A lag is a calendar distance, not a position in a possibly gapped list.
        past = [s for s in stream[:i] if ordinal(s['origin']) + lead <= now]
        forecast = _state(row['spread'], [s['spread'] for s in past])
        for driver, info in row['drivers'].items():
            widths = [s['drivers'][driver]['width'] for s in past if driver in s['drivers']]
            explanation = _state(info['width'], widths)
            instability = 1. - max(info['positive'], info['negative'], info['zero'])
            cells[driver, forecast, explanation].append(
                (abs(row['target']-row['forecast']), instability))
    return cells


def calibrate(rows):
    """Attach calibrated intervals, return counts by forecast/attribution cell."""
    streams = defaultdict(list)
    for row in rows:
        if row['mode']=='seasonal' and row['path']=='decay3' and row['arm'] in ('ph','a','b'):
            streams[row['arm'], row['method'], row['lead']].append(row)
    table = []
    for (arm, method, lead), series in sorted(streams.items()):
        series.sort(key=lambda x: x['origin'])
        if len({r['origin'] for r in series}) != len(series):
            raise ValueError("duplicate origin in E4")
        valid = []
        for r in series:
            r['calibrated'] = {}
            if r.get('spread') is not None and math.isfinite(r['spread']) and r['spread'] > 0:
                valid.append(r)
            else:
                for level in ('80', '95'):
                    r['calibrated'][level] = dict(status='invalid_scale', origin=r['origin'],
                        covered=None, lower=None, upper=None, width=None, score=None, support=0)
        inputs = [[r[k] for r in valid] for k in ('origin','target','forecast','spread')]
        for coverage in (.80,.95):
            key = str(round(coverage*100))
            calibrated = evaluation.intervals(*inputs, lead, coverage)
            for r, ci in zip(valid, calibrated, strict=True):
                r['calibrated'][key] = ci
        cells = _cells(valid, lead)
        for driver in sorted({k for r in series for k in r['drivers']}):
            for f in ('low','high'):
                for e in ('low','high'):
                    cells.setdefault((driver, f, e), [])
            invalid = [r for r in series if r['calibrated']['80']['status']=='invalid_scale'
                       and driver in r['drivers']]
            if invalid:
                table.append(dict(arm=arm, method=method, lead=lead, driver=driver,
                                  forecast='degenerate', explanation='invalid_scale',
                                  count=len(invalid), mae=None, sign_instability=None))
        for (driver, forecast, explanation), data in sorted(cells.items()):
            table.append(dict(arm=arm, method=method, lead=lead, driver=driver,
                              forecast=forecast, explanation=explanation, count=len(data),
                              mae=mean(x[0] for x in data) if data else None,
                              sign_instability=mean(x[1] for x in data) if data else None))
    return table
