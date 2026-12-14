"""Timing probes do not turn short probes into an unsupported certification."""
import pytest
from Unemployment_Forecast_Benchmark.phase4_profile import project


def sample(domain):
    data = dict(train_plain=2., train_dropout=1.)
    if domain=='real':
        data.update(infer_mc=2., explain_mc=4., infer_plain=1., baselines=1.)
    else:
        data.update(inference_mc=4., inference_plain=1., reference=1.)
    return dict(timing=data, failures=[], peak_kib=1200, seconds=sum(data.values()))


def test_no_double_charge_or_unmeasured_projection():
    real=project('real',[sample('real')]*8,steps=10,draws=50,systems=1)
    assert real['waves']==11 and real['stage_seconds']==11*(3*30+8)
    sim=project('synthetic',[sample('synthetic')]*3,steps=10,draws=10,systems=2)
    assert sim['waves']==7 and sim['stage_seconds']==7*(3*30+4*5*6+2*6)
    assert sim['peak_worker_kib']==1200
    for bad in ({'failures':['bad']},{'timing':{}},{'seconds':float('nan')}):
        with pytest.raises(ValueError):
            project('real',[{**sample('real'),**bad}],steps=1,draws=1,systems=1)
