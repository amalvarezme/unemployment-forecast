"""Training-only references and paired forecast/coalition reductions."""

__provenance__ = {
    "revision": "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v03.md",
    "sections": ["E1", "E4"], "experiments": ["E1", "E4"],
    "invariants": ["arima_prefix_matches_original", "paired_temporal_measurement"],
}

from contextlib import nullcontext
from itertools import combinations
import math
import os
import subprocess
from time import perf_counter

import numpy as np
import torch

from Unemployment_Forecast import attribution, data
from . import classical
from .temporal_rollout import rollout


def arima(prefix, leads):
    """Same exact auto.arima as E1. Only a horizon list and past y cross into R."""
    root = classical.R_ROOT
    home = root/'lib/R'
    if not leads or min(leads) < 1 or not np.isfinite(prefix).all():
        raise ValueError('invalid ARIMA leads or prefix')
    script = """
    suppressPackageStartupMessages(library(forecast))
    stopifnot(as.character(packageVersion("forecast")) == "9.0.1")
    lines <- readLines(file("stdin", open="r"))
    h <- scan(text=lines[1], quiet=TRUE)
    y <- ts(scan(text=lines[2], quiet=TRUE), frequency=12)
    model <- auto.arima(y, ic="aicc", approximation=FALSE)
    cat(sprintf("%.17g", forecast(model, h=max(h))$mean[h]))
    """
    env = dict(PATH=os.defpath, R_HOME=str(home), R_LIBS_SITE=str(home/'site-library'),
               LD_LIBRARY_PATH=str(home/'lib'), R_SHARE_DIR=str(root/'share/R/share'),
               R_INCLUDE_DIR=str(root/'share/R/include'), R_DOC_DIR=str(root/'share/doc/R'),
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', LC_ALL='C')
    request = ''.join(' '.join(map(str, values))+'\n' for values in (leads, prefix))
    result = subprocess.run([home/'bin/exec/R', '--vanilla', '--slave', '-e', script],
                            env=env, input=request, text=True, capture_output=True, timeout=900)
    if result.returncode:
        raise RuntimeError(f'ARIMA failed: {result.stderr[-600:]}')
    points = list(map(float, result.stdout.split()))
    if len(points) != len(leads) or not np.isfinite(points).all():
        raise ValueError('invalid ARIMA response')
    return points


def scenarios(z):
    hold = z[-1, 1:].expand(12, 2)
    decay = z.new_tensor([2**(-k/3) for k in range(1, 13)])
    return dict(hold=hold, decay3=decay[:, None]*hold, mean=torch.zeros_like(hold))


def _units(case, mode, j):
    y = case['raw'][:, 0]
    return (case['seasonal'][j] if mode == 'seasonal' else float(y.mean()),
            1. if case['constant'][0] else float(y.std()))


def _row(case, j, forecast, arm, mode='reference', path='reference', method='de'):
    target, scale = case['targets'][j], case['scale']
    if not math.isfinite(forecast):
        raise ArithmeticError('nonfinite level forecast')
    error = abs(target-forecast)
    return dict(origin=case['origin'], date=case['dates'][j], lead=case['leads'][j],
                arm=arm, mode=mode, path=path, method=method, scale=scale,
                target=target, forecast=forecast, mae=error, mase=error/scale if scale else None,
                crps=None, numerical_ok=True)


def baselines(rows, failures, case, samples, paths):
    leads, prefix = case['leads'], case['raw'][:, 0]
    for name, ref in [('persistence', lambda: [float(prefix[-1])]*len(leads)),
                      ('seasonal', lambda: case['seasonal']), ('arima', lambda: arima(prefix, leads))]:
        start = perf_counter()
        try:
            forecasts = ref()
        except (RuntimeError, OSError, subprocess.TimeoutExpired, ValueError) as exc:
            failures.append(dict(origin=case['origin'], arm=name, error=str(exc)))
            continue
        cost = (perf_counter()-start)/len(leads)
        for j, point in enumerate(forecasts):
            rows.append(dict(**_row(case, j, point, name), cost_seconds=cost))

    x, w, labels = samples
    # Training paths are constant: their mean equals the last input exactly.
    design = np.column_stack((np.ones(len(x)), x.numpy(), w[:, 0].numpy()))
    latest = case['z'][-data.HISTORY:].T.reshape(-1).numpy()
    for mode, y in labels.items():
        for j, h in enumerate(leads):
            start = perf_counter()
            target = y[:, j].numpy()
            ok = np.isfinite(target)
            coef, _, rank, _ = np.linalg.lstsq(design[ok], target[ok], rcond=None)
            center, scale = _units(case, mode, j)
            predictions = []
            for path, values in paths.items():
                future = np.r_[1., latest, values[:h].numpy().mean(0)]
                point = center+scale*float(future @ coef)
                predictions.append(dict(**_row(case, j, point, 'ols', mode, path),
                                        rank=int(rank), count=int(ok.sum())))
            cost = (perf_counter()-start)/len(paths)
            rows.extend(dict(**r, cost_seconds=cost) for r in predictions)


def _games(paths, median):
    """Compile both four-coalition games, evaluating identical paths only once."""
    unique, lookup = [], {}

    def index(path):
        key = path.contiguous().numpy().tobytes()
        if key not in lookup:
            lookup[key] = len(unique)
            unique.append(path)
        return lookup[key]

    groups = {name: index(path) for name, path in paths.items()}
    factual = len(unique)
    coalitions = {}
    for name, path in paths.items():
        for ref, v in [('mean', torch.zeros_like(median)), ('median', median)]:
            coalitions[name, ref] = [index(v.expand_as(path)),
                index(torch.stack((path[:, 0], v[1].expand(len(path))), 1)),
                index(torch.stack((v[0].expand(len(path)), path[:, 1]), 1)), groups[name]]
    return torch.stack(unique), groups, factual, coalitions


@torch.no_grad()
def predict(net, z, paths, meta, chunk, timing):
    from Unemployment_Forecast.uncertainty import locked

    defects = {}
    meta.update(prediction=net.stats, defects=defects, infer_seconds=0., explain_seconds=0.)
    sigma = net.log_sigma.exp().item()
    if not 0 < sigma < math.inf:
        raise ArithmeticError('nonfinite or zero observation scale')
    meta['sigma_standardized'] = sigma
    history = z[-data.HISTORY:].T.reshape(1, -1)
    unique, groups, factual, coalitions = _games(paths, torch.quantile(z[:, 1:], .5, dim=0))
    meta['unique_paths'] = len(unique)
    slices = []
    kind = 'mc' if meta['dropout'] else 'plain'
    for i in range(0, meta['draws'], chunk):
        last = min(i+chunk, meta['draws'])
        meta['draw_range'] = [i, last]
        keys = [(*meta['draw_key'], d) for d in range(i, last)]
        masks = locked(net, keys) if meta['dropout'] else nullcontext()
        packets = []
        with masks:
            for role, batch in [('infer', unique[:factual]), ('explain', unique[factual:])]:
                if not len(batch):
                    continue
                start = perf_counter()
                try:
                    drivers = batch.repeat_interleave(len(keys), dim=0)
                    initial = history.expand(len(drivers), -1)
                    outputs = rollout(net, initial, drivers, (1, 3, 6, 9, 12), defects)
                    packets.append(outputs.reshape(len(batch), len(keys), 5, -1))
                finally:
                    elapsed = perf_counter()-start
                    timing[f'{role}_{kind}'] += elapsed
                    meta[f'{role}_seconds'] += elapsed
        slices.append(torch.cat(packets))
    meta.pop('draw_range')
    start = perf_counter()
    values = torch.cat(slices, dim=1).numpy()
    effects = {}
    for key, indices in coalitions.items():
        game = values[indices]
        phi = np.stack(attribution.shapley(*game), 1)
        attribution.check(defects, 'efficiency', phi.sum(1), game[-1]-game[0])
        if meta['arm'] == 'ph':
            attribution.check(defects, 'shapley', phi[..., 0], phi[..., 1:5].sum(-1))
        effects[key] = phi
    elapsed = perf_counter()-start
    timing[f'explain_{kind}'] += elapsed
    meta['explain_seconds'] += elapsed
    return dict(meta=meta, sigma=sigma, effects=effects,
                means={k: values[v, ..., 0] for k, v in groups.items()})


def _internal(phi):
    """Take the hull after integrating and applying Shapley within each draw."""
    j, r = phi[..., 1], phi[..., 2]
    radii = .8*np.stack((abs(phi[..., 5]), abs(phi[..., 6:8]).sum(-1), abs(phi[..., 8])), -1)
    radius = radii.max(-1)
    lo, hi = float((j-radius).min()), float((j+radius).max())
    internal = j+r
    for sign in (-1, 1):
        attribution.check({}, 'internal', (j+sign*radius)+(r-sign*radius), internal)
    return dict(hull=[lo, hi], fine_sign=1 if lo > 0 else -1 if hi < 0 else None,
                internal_hull=[float(internal.min()), float(internal.max())],
                interaction=j.tolist(), resistance=r.tolist(), port=phi[..., 3].tolist(),
                residual=phi[..., 4].tolist(), family_slopes=phi[..., 5:9].tolist(),
                family_radii=radii.tolist())


def _drivers(result, effects, median):
    from Unemployment_Forecast.uncertainty import attribution_summary

    result.update(drivers={}, median_drivers={}, reference_agreement={}, member_agreement={})
    for k, name in enumerate(('cpi', 'fx')):
        values, alt = effects[:, :, k, 0], median[:, :, k, 0]
        info = attribution_summary(values)
        result['drivers'][name] = info
        result['median_drivers'][name] = attribution_summary(alt)
        result['reference_agreement'][name] = attribution.agreement(zip(values.flat, alt.flat))
        result['member_agreement'][name] = {
            key: attribution.agreement(combinations(a.mean(1), 2))
            for key, a in [('mean', values), ('median', alt)]}
        if result['arm'] == 'ph':
            internal = _internal(effects[:, :, k])
            result.setdefault('internal', {})[name] = internal
            info.update(fine_hull=internal['hull'], fine_sign=internal['fine_sign'],
                        structural_ambiguity=internal['fine_sign'] is None)


def score(rows, members, seeds, case, paths, uncertainty):
    from Unemployment_Forecast.uncertainty import mixture

    # One missing member invalidates the ensembles, not an independently
    # scheduled first-seed diagnostic. A replacement seed is never promoted.
    if not members or members[0]['meta']['seed'] != seeds[0]:
        return
    expected = len(seeds)
    meta = members[0]['meta']
    mode, arm, dropout = meta['mode'], meta['arm'], meta['dropout']
    cost = sum(m['meta'][key] for m in members
               for key in ('train_seconds', 'infer_seconds', 'explain_seconds'))
    for path in paths:
        methods = {'hybrid' if dropout else 'de': (expected, meta['draws'])}
        focal = path == 'decay3' and mode == 'seasonal'
        if dropout:
            methods.update(mc=(1, meta['draws']), hybrid6=(expected, 1))
            if meta['draws'] >= 6:
                methods['mc6'] = (1, 6)
        elif uncertainty and focal:
            methods['single'] = (1, 1)
        if len(members) != expected:
            methods = {key: budget for key, budget in methods.items() if key in ('single', 'mc', 'mc6')}
        forecasts = np.stack([m['means'][path] for m in members])
        effects = {ref: np.stack([m['effects'][path, ref] for m in members])
                   for ref in ('mean', 'median')}
        for method, (n, draws) in methods.items():
            for j, h in enumerate(case['leads']):
                start = perf_counter()
                center, scale = _units(case, mode, j)
                means = center + scale*forecasts[:n, :draws, j]
                result = _row(case, j, float(means.mean()), arm, mode, path, method)
                if focal:
                    sigmas = [scale*m['sigma'] for m in members[:n]]
                    result.update(mixture(means, sigmas, result['target']))
                    result.update(member_means=means.mean(1).tolist(), sigmas=sigmas)
                _drivers(result, *(scale*effects[ref][:n, :draws, :, j] for ref in ('mean', 'median')))
                # Charge shared fit/inference once, never multiply it by the number of reuses.
                allocation = cost/(len(case['leads'])*len(paths)) if method in ('de', 'hybrid') else 0.
                result.update(paths=n*draws, members=n, draws=draws,
                              cost_seconds=allocation+(perf_counter()-start))
                rows.append(result)
