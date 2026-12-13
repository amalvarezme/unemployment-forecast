"""The only fitted examples here precede the evaluation calendar."""

import json

import numpy as np
import pytest
import torch

from Unemployment_Forecast import data, forecast
from Unemployment_Forecast_Benchmark import classical, runner, temporal
from Unemployment_Forecast_Benchmark.temporal_rollout import rollout


def test_locked_five_lead_ledger():
    cases = temporal.windows(runner.PANEL)
    rows = temporal.ledger(cases)
    assert len(rows) == 420 == len({(r['origin'], r['lead']) for r in rows})
    assert rows[0]['date'] == '2014-02' and rows[-1]['date'] == '2021-12'
    assert {r['scale'] for r in rows} == {cases[0]['scale']}
    for c in cases:
        assert torch.equal(c['z'], torch.from_numpy(data.standardize(c['raw'])[0]))
        assert c['seasonal'] == [c['raw'][h-13, 0] for h in temporal.LEADS]
    with pytest.raises(ValueError):
        temporal.ledger([cases[1], *cases[1:]])
    with pytest.raises(ValueError):
        temporal.ledger([dict(cases[0], targets=[0.]*5), *cases[1:]])


def test_paired_masks_and_offsets():
    c = temporal.development_case(runner.PANEL)
    assert c['dates'][-1] < '2014-01'
    z = c['z']
    history, paths, labels = temporal.examples(z)
    for i, a in enumerate(range(5, len(z)-1)):
        torch.testing.assert_close(history[i], z[a-5:a+1].T.reshape(-1))
        torch.testing.assert_close(paths[i], z[a, 1:].expand(12, 2))
        for j, h in enumerate(temporal.LEADS):
            t = a+h
            if 12 <= t < len(z):
                assert labels['level'][i, j] == z[t, 0]
                assert labels['seasonal'][i, j] == z[t, 0]-z[t-12, 0]
            else:
                assert all(torch.isnan(y[i, j]) for y in labels.values())
    decay = temporal.scenarios(z)['decay3']
    torch.testing.assert_close(decay[2], z[-1, 1:]/2)
    torch.testing.assert_close(decay[-1], z[-1, 1:]/16)


def test_arima_prefix_matches_original():
    case = temporal.development_case(runner.PANEL)
    legacy = next(classical.predict([dict(case, leads=(6, 9, 12))]))
    assert temporal.arima(case['raw'][:, 0], temporal.LEADS)[-3:] == pytest.approx(legacy['auto_arima'])


@pytest.mark.parametrize('arm,width', [('ph', 16), ('a', 13), ('b', 57)])
@torch.no_grad()
def test_independent_batched_solver(arm, width):
    torch.manual_seed(1)
    net = forecast.Shell(arm, width).eval().requires_grad_(False)
    history, paths = torch.randn(2, 18, dtype=torch.float64), torch.randn(2, 12, 2, dtype=torch.float64)
    expected = torch.cat([net.forecast(x[None], w[None], 12) for x, w in zip(history, paths)])
    defects = {}
    actual = rollout(net, history, paths, temporal.LEADS, defects)
    torch.testing.assert_close(actual[..., 0], expected[:, [0, 2, 5, 8, 11]], rtol=0, atol=1e-10)
    assert defects['decoder'] < 1e-8
    if arm == 'ph':
        assert defects['channels'] < 1e-8 and defects['balance'] < 1e-8
    net.core.max_iter = 1
    with pytest.raises(ArithmeticError, match='unresolved'):
        rollout(net, history, paths, temporal.LEADS, {})


def test_paired_temporal_measurement():
    case = temporal.development_case(runner.PANEL)
    result = temporal.measure(case, steps=1, seeds=(0,), draws=6, chunk=4)
    json.dumps(result, allow_nan=False)
    assert result['failures'] == []
    assert len(result['fits']) == 9
    assert len({f['batch_hash'] for f in result['fits']}) == 1
    for arm in ('ph', 'a', 'b'):
        fits = [f for f in result['fits'] if f['arm'] == arm]
        assert len({f['initial_hash'] for f in fits}) == 1
        assert all(len(f['history']) == 1 and f['training']['residual'] <= 1e-10 for f in fits)
    rows = result['rows']
    assert len(rows) == 5*(3 + 4*2*3 + 3*5)
    for row in rows:
        assert row['mae'] == abs(row['target']-row['forecast'])
        assert row['date'] == case['dates'][temporal.LEADS.index(row['lead'])]
        if row['arm'] == 'ols':
            assert row['rank'] < 21
        if row['arm'] in ('ph', 'a', 'b'):
            if row['path'] == 'mean':
                assert all(d['zero'] == 1. for d in row['drivers'].values())
            if row['mode'] == 'seasonal' and row['path'] == 'decay3':
                assert np.isfinite(row['crps']) and row['spread'] > 0
                if row['arm'] == 'ph':
                    assert set(row['internal']) == {'cpi', 'fx'}
                    for item in row['internal'].values():
                        slopes = np.asarray(item['family_slopes'])
                        radii = np.asarray(item['family_radii'])
                        assert slopes.shape == (row['members'], row['draws'], 4)
                        np.testing.assert_allclose(radii[..., 1], .8*abs(slopes[..., 1:3]).sum(-1))
                        j = np.asarray(item['interaction'])
                        assert item['hull'] == pytest.approx([
                            (j-radii.max(-1)).min(), (j+radii.max(-1)).max()])
    for h in temporal.LEADS:
        focal = {r['method']: r for r in rows if r['lead'] == h and r['arm'] == 'ph'
                 and r['mode'] == 'seasonal' and r['path'] == 'decay3'}
        assert {k: r['paths'] for k, r in focal.items()} == dict(
            de=1, single=1, mc=6, hybrid=6, mc6=6, hybrid6=1)
        assert focal['de']['forecast'] == focal['single']['forecast']
        assert focal['mc']['forecast'] == focal['mc6']['forecast']


def test_locked_draw_chunks_and_negative_control():
    c = temporal.development_case(runner.PANEL)
    torch.manual_seed(2)
    net = forecast.Shell('ph', 16).eval().requires_grad_(False)
    shots = []
    for chunk in (1, 3):
        net.reset_stats()
        meta = dict(draws=3, dropout=True, arm='ph', draw_key=['col-predict', c['origin'], 2])
        paths = temporal.scenarios(c['z'])
        record = temporal.predict(net, c['z'], paths, meta, chunk, dict(infer_mc=0., explain_mc=0.))
        shots.append(record)
        assert max(meta['defects'].values()) < 1e-8
        assert not np.any(record['effects']['mean', 'mean'])
        assert np.ptp(record['means']['decay3'][:, 0]) > 0
    for field in ('effects', 'means'):
        for key, values in shots[0][field].items():
            np.testing.assert_allclose(values, shots[1][field][key], rtol=0, atol=1e-10)


def test_temporal_failure_is_not_replaced(monkeypatch):
    c = temporal.development_case(runner.PANEL)
    monkeypatch.setattr(temporal, 'baselines', lambda *args: None)
    monkeypatch.setattr(temporal.benchmark, 'ARMS', ('a',))
    original = temporal.predict

    def failing(net, z, paths, meta, chunk, timing):
        if meta['seed'] == 1:
            raise ArithmeticError('test failure')
        return original(net, z, paths, meta, chunk, timing)

    monkeypatch.setattr(temporal, 'predict', failing)
    result = temporal.measure(c, steps=1, seeds=(0, 1), draws=1)
    assert len(result['fits']) == 6 and len(result['failures']) == 3
    assert all(f['seed'] == 1 for f in result['failures'])
    assert {r['method'] for r in result['rows']} == {'single', 'mc'}
