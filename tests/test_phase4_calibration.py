"""Only resolved historical observations may update a future report."""
from copy import deepcopy
import pytest

from Unemployment_Forecast_Benchmark.phase4_calibration import calibrate


def stream(h):
    return [dict(arm='ph', method='de', mode='seasonal', path='decay3', lead=h,
                 origin=f'{2014+i//12}-{i%12+1:02}', target=float(i+1), forecast=0.,
                 spread=1.+i, drivers={'cpi': dict(width=i*.01, positive=.6, negative=.4, zero=0.)})
            for i in range(54)]


def test_delayed_cells_and_gaussian_calibration():
    a, b = stream(12), stream(1)
    rows = a + b
    cells = calibrate(rows)
    assert a[30]['calibrated']['95']['status']=='not_estimable'
    assert b[20]['calibrated']['80']['status']=='finite'
    assert a[31]['calibrated']['80']['support']==20
    assert a[31]['calibrated']['80']['width']==64
    assert cells and any(c['forecast']=='high' and c['explanation']=='high' for c in cells)
    other = deepcopy(rows)
    other[20]['target'] = 999.
    other[20]['drivers']['cpi']['width'] = 800.
    calibrate(other)
    assert other[31]['calibrated']==a[31]['calibrated']
    assert other[20]['calibrated']==a[20]['calibrated']
    assert a[-1]['calibrated']['80']['support']==24


def test_unsupported_scales_and_duplicate_dates():
    a = stream(3)
    with pytest.raises(ValueError):
        calibrate(a+a[:1])
    a[0]['spread']=0.
    cells=calibrate(a)
    assert a[0]['calibrated']['95']['status']=='invalid_scale'
    assert a[22]['calibrated']['80']['status']=='not_estimable'
    assert any(c['forecast']=='degenerate' for c in cells)
