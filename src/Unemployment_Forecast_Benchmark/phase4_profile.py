"""Wall-clock cost under CPU contention. No production origins or test block seeds."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import math
import multiprocessing
from pathlib import Path
import resource
from statistics import mean
import time

from . import runner
from .phase4 import _limits


def project(domain, probes, *, steps, draws, systems):
    """Scale compute units, not the trajectory count already in a measured forward."""
    if domain not in ('real','synthetic') or not probes or min(steps, draws, systems)<1:
        raise ValueError('invalid design')
    real = domain=='real'
    waves = math.ceil((84 if real else 20)/len(probes))
    estimates = []
    for sample in probes:
        measurement = sample['timing']
        required = {'train_plain','train_dropout', 'infer_mc' if real else 'inference_mc'}
        if (sample['failures'] or not math.isfinite(sample['seconds'])
                or not required.issubset(measurement)
                or any(not math.isfinite(t) or t < 0 for t in measurement.values())
                or any(measurement[k]<=0 for k in required)):
            raise ValueError('incomplete probe; no extrapolation')
        costs = {}
        for key, seconds in measurement.items():
            if key.startswith('train_'):
                factor = 300/steps
            elif real:
                factor = 50/draws if key.endswith('_mc') else 1.
            elif key=='freeze':
                factor = 1.
            else:
                factor = 12/systems * (50/draws if key=='inference_mc' else 1.)
            costs[key] = seconds*factor
        costs['other'] = max(0.,sample['seconds']-sum(measurement.values()))
        estimates.append(costs)
    parts = {k: waves*mean(e[k] for e in estimates) for k in estimates[0]}
    return dict(workers=len(probes), waves=waves, components=parts, stage_seconds=sum(parts.values()),
                peak_worker_kib=max(p['peak_kib'] for p in probes),
                min_unit_seconds=min(sum(p.values()) for p in estimates),
                max_unit_seconds=max(sum(p.values()) for p in estimates))


def _sample(job):
    from . import temporal, phase4_sim
    domain, slot, root, config = job
    torch = runner.torch
    # First Adam import/setup is a process-level overhead, never 300 optimizer steps.
    torch.optim.Adam([torch.zeros(1, requires_grad=True)])
    started = time.monotonic()
    steps, draws, chunk = (config[k] for k in ('steps','draws','chunk'))
    if domain=='real':
        case = temporal.development_case(runner.PANEL)
        if case['origin'] >= '2014-01' or max(case['dates'])>='2014-01':
            raise ValueError('probe would touch enrolled observations')
        result = temporal.measure(case, steps=steps, seeds=tuple(range(6)), draws=draws, chunk=chunk)
        if len(result['fits'])!=54 or len(result['rows'])!=210:
            result['failures'].append('missing development fits or scores')
    else:
        def lock(data):
            runner.publish(root/f'calibration-{slot}.json', data)
        result = phase4_sim.measure(slot,freeze=lock,development=True,steps=steps,draws=draws,
                                    chunk=chunk,train_size=config['train_size'],
                                    origins=config['origins'],systems=config['systems'])
        if len(result['rows'])!=5:
            result['failures'].append('missing development block scores')
    elapsed = time.monotonic()-started
    sample = dict(seconds=elapsed, timing=result['timing'], failures=result['failures'],
                  peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  rows=len(result['rows']), slot=slot, domain=domain,
                  solver_seconds=result.get('solver_seconds',{}))
    if slot==0:
        runner.publish(root/(domain+'-development.json'),result)
    runner.publish(root/f'{domain}-{slot}.json',sample)
    return sample


def _timing(root, stages):
    """Compatible per-domain serial timing inputs for the placement estimator."""
    now=datetime.now(timezone.utc).isoformat()
    for name,stage in stages.items():
        one = stage['stage_seconds']/stage['waves']
        def scale(folds):
            return dict(folds=folds,arms=1,seeds=1,epochs=1)
        row = dict(host='local',device='cpu',measuredAt=now,arm=name,unit='epoch',
                   unitsMeasured=1,secondsPerUnit=one)
        runner.publish(root/name/'timing.json',dict(schema=1,measurements=[row],
            scales=dict(poc=scale(1),full=scale(84 if name=='real' else 20))))


def measure(root, quick, chunk, workers, sim_workers=3):
    """Profile a full member set, separating optimization from inference and scoring."""
    started=time.monotonic()
    stages, failures, elapsed, configs = {}, [], {}, {}
    for kind in ('real','synthetic'):
        real=kind=='real'
        count = 1 if quick else (min(workers,8) if real else sim_workers)
        cfg = dict(steps=1 if quick else (24 if real else 60),
                   draws=6 if quick else (50 if real else max(10,chunk)), chunk=chunk,
                   systems=2, origins=2 if quick else 64, train_size=64 if quick else 2048)
        configs[kind]=cfg
        start=time.monotonic()
        with ProcessPoolExecutor(max_workers=count, initializer=_limits,
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            probes=list(pool.map(_sample,[(kind,i,root,cfg) for i in range(count)]))
        elapsed[kind]=time.monotonic()-start
        failures.extend(dict(kind=kind,slot=p['slot'],failure=f) for p in probes for f in p['failures'])
        if not quick and not failures:
            stages[kind]=project(kind,probes,steps=cfg['steps'],draws=cfg['draws'],systems=cfg['systems'])
    result=dict(scope='development', device='cpu', elapsed=elapsed, quick=quick, configs=configs,
                failures=failures, launch_authorized=False, seconds=time.monotonic()-started)
    if not quick and not failures:
        total=sum(s['stage_seconds'] for s in stages.values())
        result.update(stages=stages, compute_seconds=total, low_seconds=.8*total,
                      upper_seconds=1.2*total,
                      limitations='Short-run step and system scaling under measured contention; range is not a CI. Excludes final reports, manual review, setup and failed attempts.')
        _timing(root, stages)
    runner.publish(root/'estimate.json',result)
    return result
