"""No raw forecast path may be relabeled as a calibrated one."""
import json
from pathlib import Path
import pytest
from Unemployment_Forecast_Benchmark.phase4_output import write_report


def test_partial_report_cannot_release_evidence(tmp_path):
    report=write_report(tmp_path,[],[],[{'origin':'lost'}],[],None,True)
    assert report['status']=='incomplete'
    for name,n in [('significance',65),('significance_e4',10)]:
        data=json.loads((tmp_path/'report'/(name+'.json')).read_text())
        assert len(data)==n
        assert all(r['p_adjusted'] is None for r in data)
    assert (tmp_path/'report/tables/failures.json').is_file()
    with pytest.raises(ValueError,match='assessment'):
        write_report(tmp_path,[],[],[],[],'not allowed',True)


def test_chronology_with_single_focal_date(tmp_path):
    from Unemployment_Forecast_Benchmark.phase4_stats import LEADS
    rows=[dict(origin='2014-01',lead=h,arm='ph',mode='seasonal',path='decay3',method='de',
               target=5.,forecast=4.,mae=1.,scale=1.,crps=.9,spread=1.,drivers={},
               raw_intervals={'80':[3.,5.],'95':[2.,6.]},numerical_ok=True) for h in LEADS]
    report=write_report(tmp_path,rows,[],[],[],None,False)
    assert report['status']=='incomplete'
    forecasts=json.loads((tmp_path/'report/tables/forecasts.json').read_text())
    assert forecasts[0]['calibrated']['80']['status']=='not_estimable'
    assert len(forecasts)==5
