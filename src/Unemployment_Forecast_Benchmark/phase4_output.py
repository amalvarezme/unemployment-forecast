"""Phase 4 / E4 postprocessing only. Raw checkpoint payloads remain immutable."""
from collections import defaultdict
from pathlib import Path
import time
import numpy as np

from . import runner
from .phase4_calibration import calibrate
from .phase4_stats import analyze, LEADS


def _system_screens(block, counts):
    """Keep every system including silence. E4 is strict at 10%; E3 is inclusive."""
    for record in counts:
        strict = record['comparator'] == 'de'
        for group in ('rule', 'matched', 'unmatched', 'de_unmatched'):
            if group not in record:
                continue
            d = record[group]
            n, wrong = d['issued'], d['issued']-d['correct']
            breach = (10*wrong >= n if strict else 10*wrong > n) if n else None
            yield dict(d, block=block, group=group, risk=wrong/n if n else None,
                       breach=breach, silent=n==0, strict=strict, null=record['port']=='null',
                       **{k:record[k] for k in ('system','port','lead','policy','comparator')})


def _system_cells(block, cells):
    """Flag zero spreads, which are not evidence of low uncertainty."""
    for cell in cells:
        degenerate=bool(cell['degenerate_forecast'] or cell['degenerate_explanation'])
        yield dict(cell, block=block, contains_degenerate=degenerate,
                   regular_cell=bool(cell['n']) and not degenerate)


def _history(root, costs, tables):
    from .phase4 import read_record, _read
    if not costs:
        return []
    stamp=runner.digest(_read(root/'phase4.json'))
    history=[]
    for job in costs:
        domain, key=job['kind'], job['key']
        record=read_record(root/domain/(key+'.json'),stamp)
        if record['failures']:
            continue
        grouped=defaultdict(list)
        if domain=='real':
            for fit in record['fits']:
                label=(fit['arm'],fit['mode'],fit['dropout'])
                grouped[label].append([step['loss'] for step in fit['history']])
        else:
            block = int(key)
            tables['system_screens'].extend(_system_screens(block, record['counts']))
            tables['simulation_cells'].extend(_system_cells(block, record['cells']))
            tables['simulation_intervals'].extend(dict(r, block=block) for r in record['intervals'])
            for tag,fits in record['fits'].items():
                for fit in fits:
                    grouped['ph','simulation',tag=='dropout'].append(fit['mse'])
        for (arm,mode,dropout),loss in grouped.items():
            matrix=np.asarray(loss)
            history.append(dict(domain=domain,unit=key,arm=arm,mode=mode,dropout=dropout,
                                members=len(loss),mean=matrix.mean(0).tolist(),
                                sd=matrix.std(0,ddof=1).tolist()))
    return history


def _draw(folder, real, sim, cells, histories):
    """Plot only available evidence. Never connect missing calibration endpoints."""
    from .figures import _figure, _save, ps
    folder.mkdir(parents=True,exist_ok=True)
    for origin in ('2014-01','2020-12','00','19'):
        records=[r for r in histories if r['unit']==origin and r['arm']=='ph'
                 and r['mode'] in ('seasonal','simulation')]
        if records:
            fig,axs=_figure()
            for rec in records:
                a=np.array(rec['mean'])
                sd=np.array(rec['sd'])
                label='dropout' if rec['dropout'] else 'plain'
                ps.line_plot(axs[0],np.arange(1,len(a)+1),{label:a},bands={label:(a-sd,a+sd)})
            axs[0].legend()
            axs[0].set(xlabel='Update',ylabel='Training loss ± SD')
            _save(fig,folder,'convergence-'+origin)
    for lead in LEADS:
        groups=defaultdict(list)
        for row in real:
            if (row['lead']==lead and row['arm']=='ph' and row['mode']=='seasonal'
                    and row['path']=='decay3' and row['method'] in ('de','hybrid') and row['drivers']):
                groups[row['method']].append(row)
        for method,group in groups.items():
            series=sorted(group,key=lambda x:x['origin'])
            axis=np.arange(1,len(series)+1)
            fig,axs=_figure(4)
            raw=np.asarray([r['raw_intervals']['95'] for r in series])
            ps.line_plot(axs[0],axis,{'Observed':[r['target'] for r in series],
                'Forecast':[r['forecast'] for r in series]},bands={'Forecast':(raw[:,0],raw[:,1])})
            ci=[r['calibrated']['95'] for r in series]
            for bound in ('lower','upper'):
                axs[0].plot(axis,[r[bound] if r['status']=='finite' else np.nan for r in ci],
                            color='black',linestyle=':',linewidth=.9)
            axs[0].set_ylabel('Rate (%) · 95%')
            ps.line_plot(axs[1],axis,{k:[r['variance'][k] for r in series]
                                      for k in ('observation','member','mask')})
            axs[1].set_ylabel('Variance')
            for ax,k in zip(axs[2:],('cpi','fx')):
                effects=[r['drivers'][k] for r in series]
                ps.line_plot(ax,axis,{k:[r['mean'] for r in effects]},bands={k:(
                    [r['lo'] for r in effects],[r['hi'] for r in effects])})
                ax.axhline(0,linestyle=':',color='black')
                ax.set_ylabel(k.upper()+' · 90% range')
            axs[-1].set_xlabel('Forecast origin index')
            _save(fig,folder,f'uncertainty-{method}-{lead}')
        for driver in ('fx','cpi'):
            g=[r for r in cells if r['lead']==lead and r['arm']=='ph' and r['driver']==driver
               and r['method']=='hybrid']
            if not g:
                continue
            axes=('low','high')
            counts={(x['forecast'],x['explanation']):x['count'] for x in g}
            fig,axs=_figure()
            ps.heatmap_plot(axs[0],[[counts.get((a,b),0) for b in axes] for a in axes],
                            x_labels=list(axes),y_labels=list(axes))
            axs[0].set(xlabel=driver.upper()+' attribution uncertainty',ylabel='Forecast uncertainty')
            _save(fig,folder,f'cells-{driver}-{lead}')
        fig=None
        for name in ('consensus','magnitude','de','hybrid'):
            pts=[r['policies'][name] for r in sim if r['lead']==lead and name in r.get('policies',{})]
            pts=[p for p in pts if p['risk'] is not None and p['coverage'] is not None]
            if pts:
                if fig is None:
                    fig,axs=_figure()
                axs[0].scatter([p['coverage'] for p in pts],[p['risk'] for p in pts],label=name,s=9)
        if fig is not None:
            axs[0].axhline(.10,linestyle=':',color='black')
            axs[0].set(xlabel='Released / eligible',ylabel='Unsupported / released')
            axs[0].legend()
            _save(fig,folder,f'risk-coverage-{lead}')


def write_report(root, real, sim, failures, costs, assessment, uncertainty):
    """Use separate destinations for descriptive and externally assessed results."""
    start=time.monotonic()
    out=Path(root)/('assessed' if assessment else 'report')
    complete=(not failures and len(real)==84*(210 if uncertainty else 135)
              and len(sim)==20*5)
    if assessment and (not complete or not assessment.strip()):
        raise ValueError('assessment requires complete evidence and a written reason')
    if assessment:
        from .phase4 import freeze, _read
        freeze(out/'assessment.json',runner.digest(_read(root/'phase4.json')),assessment)
    cells=calibrate(real)
    tables=analyze(real,sim,dependence_ok=bool(assessment))
    tables.update(forecasts=real,blocks=sim,failures=failures,costs=costs,cells=cells)
    tables.update(system_screens=[], simulation_cells=[], simulation_intervals=[])
    history=_history(root,costs,tables)
    hashes={}
    for key,rows in tables.items():
        path=(out if key.startswith('significance') else out/'tables')/(key+'.json')
        runner.publish(path,rows)
        hashes[key]=runner.sha(path)
    runner.publish(out/'history.json',history)
    if complete:
        _draw(out/'figures',real,sim,cells,history)
    result=dict(scope='v03',status='complete' if complete else 'incomplete',
                uncertainty=uncertainty, assessment=assessment, failures=len(failures),
                real_rows=len(real),block_rows=len(sim),tables=hashes,
                verdicts=tables['verdicts'], seconds=time.monotonic()-start)
    runner.publish(out/'summary.json',result)
    return result
