"""Extra C_v8 evaluations run outside of (and without modifying) the trainer."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np

from evaluate import ROOT, cache, checkpoint_path, costs, load_cv8, run


def shared_path(group, step):
    return ROOT/'artifacts'/'T2'/f'{group}_{step}.npz'


def shared_costs(group,step):
    import torch
    from common_sp import enforce_strict_fp32, EVAL_SEED
    path = shared_path(group,step)
    if path.is_file():
        return
    enforce_strict_fp32(EVAL_SEED,label=f'C_v8/T2/{group}/{step}')
    ag,_,_ = load_cv8(checkpoint_path(group,step),group,step)
    with np.load(cache('D0',275000)/'first_life.npz') as trace:
        obs, action = trace['obs'],trace['action']
        data = {k:trace[k] for k in ('scenario_id','track_id','tick')}
    preds = []
    with torch.no_grad():
        for i in range(0,len(obs),1024):
            z=ag.model.encode(torch.as_tensor(obs[i:i+1024],device=ag.device),None)
            a=torch.as_tensor(action[i:i+1024],device=ag.device)
            preds.append(costs(ag,z,a).cpu().numpy())
    pred = np.concatenate(preds)
    if not np.isfinite(pred).all():
        raise ValueError(f'Nonfinite T2 prediction for {group}@{step}')
    path.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as td:
        tmp=Path(td)/path.name
        np.savez(tmp,**data,cost_head=pred[:,0],cost_q1=pred[:,1],cost_q2=pred[:,2])
        tmp.replace(path)
    print('T2',group,step,len(pred),'predicted head/Q1/Q2:',pred.mean(axis=0),flush=True)


def extras(group):
    if group=='D0':
        for step in (275000,200000,300000,150000,175000,225000,250000):
            run(group,step)
    for step in ((200000,250000,275000,300000) if group=='D0' else (300000,)):
        shared_costs(group,step)
    for step in ((200000,300000) if group in ('D0','C') else (300000,)):
        for cohort in ('independent','fresh'):
            run(group,step,cohort)
    if group=='D0':
        for step in (200000,275000,300000):
            run(group,step,variant='mixed_actor')
            for repeat in (1,2,3):
                for variant in ('default_random','mixed_random'):
                    run(group,step,variant=variant,repeat=repeat)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--group',choices=('D0',*'REABC','all'),default='D0')
    group=cli.parse_args().group
    for g in (('D0',*'REABC') if group=='all' else (group,)):
        extras(g)
