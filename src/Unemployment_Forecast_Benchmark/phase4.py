"""Isolated v03 execution. Profiles never share a directory or seeds with a study."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import resource
import time

from . import runner

EXPERIMENT = "experiments-retrospective-unemployment-forecasting-and-selective-shapley-v03.md"
PROTOCOL = "27aae3ecddbad62929ed2199bf6f929093b76189230a26eb403328e5b675bbd5"
PROPOSAL = "research-concept-hamiltonian-informed-neural-forecasting-of-unemployment-r08.md"


def _read(path):
    return json.loads(path.read_text())


def checked_root(path):
    root = Path(path).resolve()
    if root.is_relative_to(runner.PRODUCT.resolve()):
        raise ValueError("use a separate output directory outside the existing product")
    return root


@contextmanager
def exclusive(root):
    # Use the directory itself so a refused run never writes lock files into prior evidence.
    root.mkdir(parents=True, exist_ok=True)
    fd = os.open(root, os.O_DIRECTORY | os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def prepare(root, specification):
    marker = root/'phase4.json'
    stamp = runner.digest(specification)
    if marker.exists():
        if runner.digest(_read(marker)) != stamp:
            raise ValueError('different protocol, code or settings; use a new root')
    elif any(root.iterdir()):
        raise ValueError('phase 4 needs an empty directory or its own matching manifest')
    else:
        runner.publish(marker, specification)
    return stamp


def checkpoint(path, stamp, payload):
    record = dict(key=path.stem, stamp=stamp, kind=path.parent.name, payload=payload)
    runner.publish(path, dict(record, digest=runner.digest(record)))


def read_record(path, stamp):
    if not path.is_file():
        raise ValueError(f'incomplete run: missing {path.name}')
    obj = _read(path)
    checksum = obj.pop('digest', None)
    if (checksum != runner.digest(obj) or obj.get('stamp') != stamp
            or obj.get('key') != path.stem or obj.get('kind') != path.parent.name):
        raise ValueError(f'changed checkpoint: {path}')
    return obj['payload']


def freeze(path, stamp, payload):
    if path.exists():
        if runner.digest(read_record(path, stamp)) != runner.digest(payload):
            raise ValueError('pre-test decision does not match the original freeze')
    else:
        checkpoint(path, stamp, payload)


def specification(config):
    docs = {f'experiments/{EXPERIMENT}': PROTOCOL,
            f'proposals/{PROPOSAL}': runner.DOCUMENTS[f'proposals/{PROPOSAL}']}
    for path, expected in docs.items():
        if runner.sha(runner.PANEL.parents[1]/path) != expected:
            raise ValueError(f'changed study document: {path}')
    runner.verify_panel(runner.PANEL)
    spec = runner._experiment_stamp(config)
    spec.update(documents=docs, protocol='v03', enrollment=runner.LOCK,
                r_packages=runner.sha(runner.REPO/'tools/forecast-sha256.txt'))
    return spec


def _limits():
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def _verify_result(root, kind, key, stamp):
    result = read_record(root/kind/(key+'.json'), stamp)
    if kind=='synthetic' and not result['failures']:
        snapshot = read_record(root/'frozen'/(key+'.json'), stamp)
        if runner.digest(snapshot)!=runner.digest(result['frozen']):
            raise ValueError('inconsistent calibration/test boundary')
    return result


def _unit(job):
    from . import phase4_sim, temporal
    root, kind, key, case, stamp, cfg = job
    path = root/kind/(key+'.json')
    if not path.exists():
        start = time.monotonic()
        if kind == 'real':
            record = temporal.measure(case, chunk=cfg['chunk'], uncertainty=cfg['uncertainty'])
        else:
            def lock(obj):
                freeze(root/'frozen'/(key+'.json'), stamp, obj)
            record = phase4_sim.measure(int(key), freeze=lock, chunk=cfg['chunk'],
                                        uncertainty=cfg['uncertainty'])
        record['elapsed'] = time.monotonic()-start
        record['maxrss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        checkpoint(path, stamp, record)
    return len(_verify_result(root, kind, key, stamp)['failures'])


def _collect(root, stamp, cases):
    real, synthetic, failures, runtimes = [], [], [], []
    for kind, keys, table in (('real', [c['origin'] for c in cases], real),
                              ('synthetic', [f'{i:02d}' for i in range(20)], synthetic)):
        for key in keys:
            rec = _verify_result(root, kind, key, stamp)
            runtimes.append(dict(kind=kind,key=key,seconds=rec['elapsed'],
                                 peak_kib=rec['maxrss_kib'],components=rec['timing']))
            failures.extend(dict(kind=kind, key=key, failure=f) for f in rec['failures'])
            if not rec['failures']:
                table.extend(rec['rows'])
    return real, synthetic, failures, runtimes


def execute(args, root):
    from . import temporal
    cfg = dict(scope='v03', chunk=args.chunk, uncertainty=args.uncertainty,
               seeds=runner.SEEDS, steps=300, draws=50)
    cases = temporal.windows(runner.PANEL)
    ledger = temporal.ledger(cases)
    spec = specification(dict(cfg, ledger=runner.digest(ledger)))
    with exclusive(root):
        if args.report and not (root/'phase4.json').is_file():
            raise ValueError('incomplete campaign')
        stamp = prepare(root, spec)
        if args.report and not (root/'ledger.json').is_file():
            raise ValueError('incomplete ledger')
        freeze(root/'ledger.json', stamp, ledger)
        if args.report:
            from .phase4_output import write_report
            assessed = args.dependence_reason
            if assessed and not assessed.strip():
                raise ValueError('empty dependence assessment')
            real, sim, failures, costs = _collect(root, stamp, cases)
            if failures and assessed:
                raise ValueError('do not approve inference with missing observations')
            return write_report(root, real, sim, failures, costs, assessed, args.uncertainty)
        kind = 'real' if args.real else 'synthetic'
        units = ([(c['origin'],c) for c in cases] if args.real
                 else [(f'{i:02d}', None) for i in range(20)])
        jobs = [(root, kind, key, case, stamp, cfg) for key,case in units]
        start = time.monotonic()
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_limits,
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            failures = sum(pool.map(_unit, jobs))
        return dict(scope='v03', stage=kind, units=len(units), failures=failures,
                    elapsed=time.monotonic()-start)


def profile(args, root):
    from .phase4_profile import measure
    with exclusive(root):
        if any(root.iterdir()):
            raise ValueError('use an empty directory for a development profile')
        spec = specification(dict(scope='development', quick=args.quick, chunk=args.chunk, workers=args.workers, sim_workers=args.sim_workers))
        prepare(root, spec)
        return measure(root, args.quick, args.chunk, args.workers, args.sim_workers)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    actions=p.add_mutually_exclusive_group(required=True)
    actions.add_argument('--real',action='store_true',help='84 Colombian origins; locks the five-lead ledger')
    actions.add_argument('--synthetic',action='store_true',help='20 independent blocks with a pre-test freeze')
    actions.add_argument('--report',action='store_true',help='check all records and summarize; no fitting')
    actions.add_argument('--profile',action='store_true',help='isolated pre-2014 and development-seed cost probe including E4')
    p.add_argument('--out',type=Path,required=True,help='separate v03 directory, never the legacy product')
    p.add_argument('--uncertainty',action='store_true',help='include E4 on both stages and their report; implied in profile')
    p.add_argument('--quick',action='store_true',help='profile smoke only; no runtime extrapolation')
    p.add_argument('--workers',type=int,default=1,help='1–12 CPU workers; for profiles use at most 8 for Colombia')
    p.add_argument('--sim-workers',type=int,default=3,help='synthetic CPU contention for --profile only (1–8)')
    p.add_argument('--chunk',type=int,default=10,help='1–50 paired masks in one batch')
    p.add_argument('--confirm-full',action='store_true',help='required for explicitly authorized full fitting only')
    p.add_argument('--dependence-reason',help='report only: external acceptance of temporal assumptions, with justification')
    args=p.parse_args(argv)
    if args.sim_workers!=3 and not args.profile:
        p.error("--sim-workers applies only to --profile")
    if not 1<=args.sim_workers<=8:
        p.error("expected 1–8 synthetic profiling workers")
    if not (1<=args.chunk<=50 and 1<=args.workers<=12):
        p.error('expected 1–12 workers, 1–50 masks per chunk')
    if (args.real or args.synthetic) != args.confirm_full:
        p.error('--confirm-full is required only for full fitting')
    if args.quick and not args.profile or args.dependence_reason is not None and not args.report:
        p.error('use --quick only for --profile and --dependence-reason only for --report')
    root=checked_root(args.out)
    if args.report and not root.is_dir():
        raise ValueError('incomplete campaign')
    _limits()
    result=profile(args,root) if args.profile else execute(args, root)
    print(runner.serialize(result))
    if result.get('failures'):
        raise SystemExit('failures retained; not a successful run')


if __name__=='__main__':
    main()
