"""From this directory run ./run_cpu.sh. C_v12 is read-only outside this folder."""
from pathlib import Path
import os
import sys

HOME = Path(__file__).resolve().parent
if os.getpriority(os.PRIO_PROCESS,0)<15:
    os.nice(15-os.getpriority(os.PRIO_PROCESS,0))
sys.dont_write_bytecode=True
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
                  MKL_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2',MPLBACKEND='Agg',
                  MPLCONFIGDIR=str(HOME/'.mpl'),XDG_CACHE_HOME=str(HOME/'.cache'),TMPDIR=str(HOME))
import argparse
import gc
import time
import json
from collections import defaultdict
import numpy as np
import pandas as pd
import torch

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
from inputs import ROOT,OUT,EARLY,GROUPS,COUNTS,folder,ready,cars,complete_indices
from inputs import replay_sample,common_sample,first_frames,reference
import network,tail,vehicles
from measure import describe

CACHE = OUT/'nodes'
KEY = ('experiment','model','method','seed','step','cohort','source')


def write(df,dst):
    tmp = dst.with_suffix('.partial')
    df.to_csv(tmp,index=False,float_format='%.12g')
    tmp.replace(dst)


def tag(group,step,source,cohort):
    return dict(zip(KEY,('C_v12',group,group[0],int(group[1]),step,cohort,source)))


def immediate():
    """All remaining V12 diagnostic archives, on-policy one-step labels only."""
    rows = []
    table = pd.read_csv(OUT/'vehicles/coverage.csv')
    for r in table[table.status.eq('complete')].itertuples():
        f = folder(r.model,r.step,r.cohort)
        path = f/'readout_frames.npz'
        if not path.exists():
            continue
        with np.load(path) as x:
            tick,event,goal,limit,sc,tr = (x[k] for k in ('tick','event','reached','true_time_limit','scenario_id','track_id'))
            v,sta,first,typ,m = complete_indices(tick,event,goal,limit,[sc,tr])
            df = cars(r.model,r.step,r.cohort).loc[pd.MultiIndex.from_arrays([sc[sta],tr[sta]])]
            assert len(df)==COUNTS[r.cohort] and df.index.is_unique
            assert np.array_equal(m,x['clean_before']) and np.array_equal(np.where(first<999,first,-1),df.first_incident_tick)
            assert np.array_equal(typ,df.first_incident_collision+2*df.first_incident_offroad)
            assert np.array_equal(np.diff(np.r_[sta,len(tick)]),df.episode_length)
            probs = x['joint_probs']
            for name,sel in [('first',tick==0),('clean',m),('all',tick>=0)]:
                pred = probs[sel,2:].sum(1)
                truth = event[sel]!=0
                sg = goal[sel]&~truth
                rows.append(dict(**tag(r.model,r.step,'deployment_readout',r.cohort), scope=name,
                    frames=int(sel.sum()),vehicles=len(sta),obs='obs' in x,fields=' '.join(x.files),
                    incidents=int(truth.sum()),pred_incident=pred.mean(),brier_incident=np.mean((pred-truth)**2),
                    clean_goals=int(sg.sum()),pred_clean_goal=probs[sel,1].mean(),
                    brier_goal=np.mean((probs[sel,1]-sg)**2),drive_mae=np.abs(x['drive_pred'][sel]-x['drive_true'][sel]).mean()))
    write(pd.DataFrame(rows),OUT/'deployment_readout.csv')
    # The central partial summary can lag an active group's last committed evaluation.
    # Read only newline-terminated records up to that group's last fixed evaluation.
    def logged(path,key,stop):
        with path.open() as handle:
            for line in handle:
                if not line.endswith('\n'):
                    return
                item = json.loads(line)
                if item[key]>stop:
                    return
                yield item
                if item[key]==stop:
                    return
    bp = json.loads((ROOT/'configs/experiment.json').read_text())['safety']['b_P']
    gradients = pd.read_csv(ROOT/'analysis/gradients.csv')
    logged_rows = []
    complete = table[(table.status=='complete')&(table.cohort=='fixed')]
    for name,part in complete.groupby('model'):
        stop = part.step.max()
        known = gradients[(gradients.model==name)&(gradients.step<=stop)]
        hist = ROOT/name/'logs'
        logged_rows.extend(known.to_dict('records'))
        if stop<2000 or len(known)==stop//2000:
            continue
        empirical = {r['gradient_updates']:r['empirical'] for r in logged(hist/'training.jsonl','gradient_updates',stop)}
        for r in logged(hist/'m1.jsonl','step',stop):
            if r['step'] in known.step.values or r['step'] not in empirical:
                continue
            e = empirical[r['step']]
            assert r['lambda_eff']==e['lambda_eff']
            r.update(model=name,method=name[0],seed=int(name[1]),p_obs=e['p_obs'],b_P=bp,d_k=e['d_k'])
            if name[0]=='R':
                r.update(safety_applied=r['g_explicit'],reward_applied=r['g_R']/(1+r['lambda_eff']))
            elif r.get('cos_selected') is not None:
                r.update(angle_deg_selected=np.degrees(np.arccos(np.clip(r['cos_selected'],-1.,1.))))
            logged_rows.append(r)
    g = pd.DataFrame(logged_rows).assign(experiment='C_v12',cohort='train')
    write(g[['experiment','cohort','model','method','seed','step','lambda_eff','b_P','d_k','p_obs','angle_deg_selected',
             'safety_applied','safety_temporal_applied','reward_applied','scale']].sort_values(['model','step']),
          OUT/'logged_gradients.csv')


def schedule():
    for g in GROUPS:
        for step in ((100000,200000,300000) if g[1]=='1' else (300000,)):
            if ready(g,step):
                p = ROOT/g/'checkpoints'/f'resume-{step:08d}.pt'
                if p.is_file():
                    yield g,step,p,True
    for g in GROUPS:
        for step in EARLY:
            if ready(g,step):
                p = ROOT/g/'checkpoints'/f'step-{step:08d}.pt'
                if p.is_file():
                    yield g,step,p,False


def node(group,step,path,full,shared,pool):
    start = time.monotonic()
    dest = CACHE/f'{group}_{step}'
    dest.mkdir(exist_ok=True)
    saved = torch.load(path,map_location='cpu',mmap=True,weights_only=False)
    assert (saved['experiment'],saved['group'],saved['gradient_updates'],saved['spec']['seed'])==(
        'C_v12',group,step,int(group[1]))
    ag,read = network.build(saved)
    out = defaultdict(list)
    def consume(source,cohort,d,**extra):
        result = defaultdict(list)
        describe(result,d,source,ag,read,contrast=(step==300000),**extra)
        for table,rows in result.items():
            if table in ('calibration','bins'):
                family = {'replay':'replay','V9_D_300K':'public'}.get(source,'deployment')
                table = family+'_'+table
            out[table].extend(dict(**tag(group,step,source,cohort),**row) for row in rows)
        print(group,step,source,'frames',len(d['v']),round(time.monotonic()-start,1),'s',flush=True)
    consume('fixed_start','fixed',first_frames(shared,group,step))
    if full:
        d,spans,ids,size = replay_sample(saved)
        write(ids.assign(**tag(group,step,'replay','train')),dest/'ids.csv')
        consume('replay','train',d,**size)
        del d
        out['tail'] = [dict(**tag(group,step,'replay','train'),**r) for r in tail.run(ag,read,saved,spans)]
        consume('V9_D_300K','fixed',pool)
    elif group[0]=='R':
        consume('fixed_R_reference','fixed',reference(shared,group,step))
    for table,rows in out.items():
        write(pd.DataFrame(rows),dest/(table+'.csv'))
    (dest/'done.json').write_text(json.dumps(dict(group=group,step=step,full=full,tables=list(out))))
    print('saved',dest.name,round(time.monotonic()-start,1),'s',flush=True)


def collect():
    tables = defaultdict(list)
    for mark in sorted(CACHE.glob('*/done.json')):
        for file in json.loads(mark.read_text())['tables']:
            tables[file].append(pd.read_csv(mark.parent/(file+'.csv')))
    for key,parts in tables.items():
        data = pd.concat(parts,ignore_index=True)
        write(data,OUT/f'{key}.csv')


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--refresh',action='store_true',help='rebuild reports from completed diagnostics only')
    args.add_argument('--compute-only',action='store_true',help='refresh data without redrawing the report')
    opt = args.parse_args()
    CACHE.mkdir(exist_ok=True)
    vehicles.run()
    immediate()
    if not opt.refresh:
        todo = [q for q in schedule() if not (CACHE/f'{q[0]}_{q[1]}'/'done.json').exists()]
        if todo:
            shared,pool = common_sample()
            for job in todo:
                node(*job,shared,pool)
                gc.collect()
    collect()
    if not opt.compute_only:
        from findings import report
        report()


if __name__=='__main__':
    main()
