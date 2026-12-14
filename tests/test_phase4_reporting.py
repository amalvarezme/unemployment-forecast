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


def test_unsupported_systems_and_silent_groups_are_not_pooled_away():
    from Unemployment_Forecast_Benchmark.phase4_output import _system_screens
    def rate(issued,correct):
        return dict(issued=issued,correct=correct,eligible=20)
    cells=[dict(system=i,port='port1',lead=6,policy=policy,comparator='de' if policy=='hybrid' else 'magnitude',
                rule=rate(10,9), matched=rate(0,0),unmatched=rate(12,10))
           for i,policy in enumerate(['hybrid','separate'])]
    rows=list(_system_screens(7,cells))
    assert rows[0]['block']==7 and rows[0]['breach'] and not rows[0]['silent']
    assert rows[1]['breach'] is None and rows[1]['silent']
    assert rows[2]['breach'] and rows[2]['group']=='unmatched'
    assert rows[3]['breach'] is False


def test_synthetic_uncertainty_marks_degenerate_cells():
    from Unemployment_Forecast_Benchmark.phase4_output import _system_cells
    cells=[dict(n=64,degenerate_forecast=64,degenerate_explanation=64),
           dict(n=4,degenerate_forecast=0,degenerate_explanation=0)]
    a,b=_system_cells(0,cells)
    assert a['block']==0 and a['contains_degenerate'] and not a['regular_cell']
    assert b['regular_cell']
