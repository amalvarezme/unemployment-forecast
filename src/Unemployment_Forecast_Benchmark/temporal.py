"""Expanding Colombian Phase 4 cases. No fitting or evidence writes on import."""

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v03.md",
    "sections": ["E1", "E4"], "experiments": ["E1", "E4"],
    "invariants": ["locked_five_lead_ledger", "paired_masks_and_offsets", "paired_temporal_measurement"],
}

from contextlib import nullcontext
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from Unemployment_Forecast import data, forecast
from . import benchmark, runner
from .temporal_scores import arima, baselines, predict, scenarios, score

LEADS = (1, 3, 6, 9, 12)
SERIES = 'ilo:COL:COL.BA_358.AGE_10YRBANDS_TOTAL.SEX_T.M'
PRICE = 'inflation_yoy_pct'
START = '2010-02'


def _month(origin, h=0):
    year, month = divmod(data.ordinal(origin)+h, 12)
    return f'{year}-{month+1:02}'


def _series(panel, end):
    rows = {}
    for record in data._read(Path(panel)/'panel.csv'):
        date = record['period']
        if record['series'] != SERIES or not START <= date <= end:
            continue
        if date in rows or record['iso'] != 'COL' or record['frequency'] != 'M':
            raise ValueError('duplicate or invalid Colombian observation')
        rows[date] = record
    if sorted(rows) != [_month(START, i) for i in range(data.ordinal(end)-data.ordinal(START)+1)]:
        raise ValueError('gap in Colombian series')
    return rows


def _case(origin, rows, raw, z, scale):
    dates = [_month(origin, h) for h in LEADS]
    targets = [float(rows[d]['unemployment_pct']) for d in dates]
    if not np.isfinite(targets).all():
        raise ValueError('missing Colombian outcome')
    return dict(track='COL-M', iso='COL', series=SERIES, price_column=PRICE,
                variant='price_check', start=START, origin=origin, cutoff=origin, lag=0,
                raw=raw, z=z, constant=(np.ptp(raw, axis=0) == 0).tolist(),
                scale=scale, leads=LEADS, dates=dates, targets=targets,
                seasonal=[float(raw[h-13, 0]) for h in LEADS])


def development_case(panel):
    """Time on the last development origin whose 12-month label precedes enrollment."""
    runner.verify_panel(panel)
    rows = _series(panel, '2013-12')
    raw = np.array([[float(rows[d][key]) for key in ('unemployment_pct', PRICE, 'gem_fx_lcu_usd')]
                    for d in sorted(rows) if d <= '2012-12'])
    z, _ = data.standardize(raw)
    scale = float(np.abs(raw[12:, 0]-raw[:-12, 0]).mean()) or None
    return _case('2012-12', rows, raw, torch.from_numpy(z), scale)


def windows(panel):
    """Keep the three enrolled leads intact; derive only the two shorter labels."""
    runner.verify_panel(panel)
    rows = _series(panel, '2021-12')
    keys = [k for k in data._read(Path(panel)/'temporal/enrollment/keys.csv')
            if k['scenario'] == 'COL-M' and k['variant'] == 'price_check']
    if len(keys) != 252 or any(k['price_column'] != PRICE or k['series'] != SERIES
            or k['iso'] != 'COL' or k['cutoff'] != k['origin']
            or k['horizon_months'] != k['horizon_periods'] for k in keys):
        raise ValueError('changed COL-M enrollment')
    cases = []
    for i in range(84):
        origin = _month('2014-01', i)
        enrolled = data.window(panel, 'COL-M', 'COL', origin)
        case = _case(origin, rows, enrolled['raw'], enrolled['z'], enrolled['scale'])
        if (enrolled['start'] != START or enrolled['dates'] != case['dates'][2:]
                or enrolled['targets'] != case['targets'][2:]):
            raise ValueError('changed enrollment or target')
        case['source_hash'] = runner.digest(_records(case))
        cases.append(case)
    ledger(cases)
    return cases


def _records(c):
    label = {k: c[k] for k in ('track', 'iso', 'series', 'variant', 'price_column', 'start',
                               'origin', 'cutoff', 'lag', 'scale')}
    prefix = hashlib.sha256(c['raw'].astype('<f8', copy=False).tobytes()).hexdigest()
    return [dict(**label, prefix=prefix, lead=h, date=d, target=y, seasonal=s,
                 source='derived' if h < 6 else 'enrolled')
            for h, d, y, s in zip(c['leads'], c['dates'], c['targets'], c['seasonal'], strict=True)]


def ledger(cases):
    """Canonical hash input for the separate pre-fit 84×5 ledger."""
    if len(cases) != 84:
        raise ValueError('expected 84 Colombian origins')
    records = []
    for i, case in enumerate(cases):
        rows = _records(case)
        if (case['origin'] != _month('2014-01', i) or case['leads'] != LEADS
                or len(case['raw']) != 48+i or case['scale'] != cases[0]['scale']
                or case['source_hash'] != runner.digest(rows)):
            raise ValueError('discontinuous or altered Colombian ledger')
        records.extend(rows)
    return records


def examples(z):
    """Mask level and correction identically, including left-censored short leads."""
    history, inputs, level = data.examples(z, LEADS)
    dates = torch.arange(data.HISTORY-1, len(z)-1)[:, None]+torch.tensor(LEADS)
    level[dates < 12] = torch.nan
    correction = level-z[(dates-12).clamp_min(0), 0]
    if not torch.isfinite(level).any(0).all():
        raise ValueError('missing eligible training lead')
    return history, inputs, dict(level=level, seasonal=correction)


def _fit(width, examples_, batches, meta):
    from Unemployment_Forecast.uncertainty import locked

    x, w, labels = examples_
    target = labels[meta['mode']]
    torch.manual_seed(meta['seed'])
    net = forecast.Shell(meta['arm'], width)
    init = b''.join(p.detach().numpy().tobytes() for p in net.parameters())
    meta.update(initial_hash=hashlib.sha256(init).hexdigest(), parameters=forecast.params(net),
                width=width, training=net.stats, history=[], counts=torch.isfinite(target).sum(0).tolist())
    opt = torch.optim.Adam(net.parameters(), lr=forecast.LR)
    indices = [h-1 for h in LEADS]
    for i, idx in enumerate(batches):
        if i == forecast.LATE:
            opt.param_groups[0]['lr'] = forecast.LR_LATE
        opt.zero_grad()
        if meta['dropout']:
            keys = [(*meta['train_key'], i, slot) for slot in range(len(idx))]
            masks = locked(net, keys)
        else:
            masks = nullcontext()
        with masks:
            means = net.forecast(x[idx], w[idx], max(LEADS))[:, indices]
        y = target[idx]
        ok = torch.isfinite(y)
        residual = (torch.where(ok, y, 0.)-means)/net.log_sigma.exp()
        nll = .5*residual.square()+net.log_sigma
        count = ok.sum(0)
        per_lead = torch.where(ok, nll, 0.).sum(0)/count.clamp_min(1)
        loss = per_lead[count > 0].mean()
        if not torch.isfinite(loss):
            raise ArithmeticError(f'nonfinite loss at step {i+1}')
        meta['history'].append(dict(step=i+1, loss=loss.item(), log_scale=net.log_sigma.item(),
                                    loss_data=loss.item()-net.log_sigma.item()))
        loss.backward()
        opt.step()
    if not all(torch.isfinite(p).all() for p in net.parameters()):
        raise ArithmeticError('nonfinite parameters')
    net.eval().requires_grad_(False)
    net.reset_stats()
    return net


def measure(case, *, steps=300, seeds=runner.SEEDS, draws=50, chunk=10, uncertainty=True):
    """One origin. Fit once per seed and regime; an incomplete ensemble is not pooled."""
    if (not seeds or len(set(seeds)) != len(seeds) or min(steps, draws, chunk) < 1
            or tuple(case['leads']) != LEADS):
        raise ValueError('invalid temporal budget or leads')
    if case['origin'] >= '2014-01' and case.get('source_hash') != runner.digest(_records(case)):
        raise ValueError('case changed after enrollment')
    z, origin = case['z'], case['origin']
    if not torch.equal(z, torch.from_numpy(data.standardize(case['raw'])[0])):
        raise ValueError('transformation does not match training prefix')
    timing = dict.fromkeys(('train_plain', 'train_dropout', 'infer_plain', 'infer_mc',
                            'explain_plain', 'explain_mc', 'baselines', 'scoring'), 0.)
    rows, failures, fits = [], [], []
    samples = examples(z)
    widths, _ = forecast.matched_widths()
    batches = {}
    for seed in seeds:
        stream = int(runner.digest(['temporal', 'batch', origin, seed])[:15], 16)
        gen = torch.Generator().manual_seed(stream)
        idx = torch.randint(len(samples[0]), (steps, forecast.BATCH), generator=gen)
        batches[seed] = (stream, idx, hashlib.sha256(idx.numpy().tobytes()).hexdigest())
    paths = scenarios(z)
    start = perf_counter()
    baselines(rows, failures, case, samples, paths)
    timing['baselines'] = perf_counter()-start
    for arm in benchmark.ARMS:
        for mode, dropout in [('level', False), ('seasonal', False)] + (
                [('seasonal', True)] if uncertainty else []):
            members = []
            scenarios_ = {'decay3': paths['decay3']} if dropout else paths
            for seed in seeds:
                stream, idx, batch_hash = batches[seed]
                key = dict(origin=origin, arm=arm, mode=mode, seed=seed, dropout=dropout)
                meta = dict(**key, steps=steps, batch_seed=stream, batch_hash=batch_hash,
                            train_key=['col-train', origin, seed], draw_key=['col-predict', origin, seed],
                            draws=draws if dropout else 1, batch=forecast.BATCH)
                fits.append(meta)
                try:
                    start = perf_counter()
                    try:
                        net = _fit(widths[arm], samples, idx, meta)
                    finally:
                        meta['train_seconds'] = perf_counter()-start
                        timing['train_dropout' if dropout else 'train_plain'] += meta['train_seconds']
                    members.append(predict(net, z, scenarios_, meta, chunk, timing))
                except ArithmeticError as exc:
                    failures.append(dict(**key, error=str(exc), draw_range=meta.get('draw_range'),
                                         updates=len(meta['history'])))
            start = perf_counter()
            score(rows, members, seeds, case, scenarios_, uncertainty)
            timing['scoring'] += perf_counter()-start
    return dict(rows=rows, timing=timing, failures=failures, fits=fits)
