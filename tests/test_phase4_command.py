"""CLI isolation and experiment identity. Never run a production task here."""
import json
from unittest.mock import patch
import pytest

from Unemployment_Forecast_Benchmark import phase4 as cli


def test_phase4_profile_isolated(tmp_path):
    target = tmp_path/'dev'
    with patch.object(cli, 'execute', side_effect=AssertionError('production')), \
         patch.object(cli, 'profile', return_value={'scope':'development'}) as call:
        cli.main(['--profile','--out',str(target)])
        assert call.call_count == 1
    with pytest.raises(SystemExit):
        cli.main(['--real', '--out', str(target)])
    with pytest.raises(ValueError):
        cli.main(['--profile','--out', str(cli.runner.PRODUCT/'Results')])


def test_no_overwrite_or_early_reporting(tmp_path):
    root = tmp_path/'job'
    root.mkdir()
    p = root/'prior.json'
    p.write_text('{}')
    with pytest.raises(ValueError,match='empty'):
        cli.prepare(root, {'doc':1})
    assert p.read_text()=='{}'
    with pytest.raises(ValueError,match='incomplete'):
        cli.main(['--report','--out',str(tmp_path/'absent')])
    assert not (tmp_path/'absent').exists()


def test_frozen_artifact_and_resume(tmp_path):
    doc = {'scope':'development'}
    stamp = cli.prepare(tmp_path, doc)
    assert stamp == cli.prepare(tmp_path,doc)
    with pytest.raises(ValueError,match='different'):
        cli.prepare(tmp_path,{'scope':'v03'})
    item=tmp_path/'freeze.json'
    cli.freeze(item,stamp,{'rank':[1]})
    cli.freeze(item,stamp,{'rank':[1]})
    with pytest.raises(ValueError):
        cli.freeze(item,stamp,{'rank':[2]})
    cut=tmp_path/'real'/'2014-01.json'
    cli.checkpoint(cut,stamp,{'rows':[], 'failures':[]})
    assert cli.read_record(cut,stamp)['rows']==[]
    data=json.loads(cut.read_text())
    data['payload']['rows'].append(1)
    cut.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='checkpoint'):
        cli.read_record(cut,stamp)
