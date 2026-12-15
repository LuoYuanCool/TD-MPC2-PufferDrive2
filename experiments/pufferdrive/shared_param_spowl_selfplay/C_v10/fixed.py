"""Exact gradients of the deployed deterministic Actor on one fixed clean state set."""
import numpy as np
import torch, csv, json, time
from cv10_model import *
from marginal import alignment,holdout
base=cv4.base

def inspect(group,k,held=None):
    ck=ROOT/group/'checkpoints'/f'step-{k:08d}.pt'
    data=torch.load(ck,weights_only=False,map_location='cpu',mmap=True)
    assert data['gradient_updates']==k and data['group']==group
    ag,_,_=create_agent(data['native_layout'],group,compile_flag=False)
    ag.load(data)
    ag.scale.load_state_dict(data['scale'])
    ag.model.eval()
    if held is None:held=holdout(ag)
    obs,long,amp=held
    z=ag.model.encode(obs,None).detach()
    a=ag.model._pi(z).chunk(2,-1)[0].tanh()
    task=-ag.scale(amp*task_scores(ag,z,a)[0])
    cost=safety_members(ag,z,a,detach=True)[0].mean(0)/data['calibration']['b_P']
    params=list(ag.model._pi.parameters())
    v={name+suffix:vec((x*mask).mean(),params) for name,x in [('T',task),('C',cost)] for suffix,mask in [('S',~long),('L',long)]}
    lam=data['pid_readings']['lambda_eff']
    record=dict(group=group,step=k,lambda_eff=lam,n=len(obs),n_long=int(long.sum()),scale=float(ag.scale.value),**{'g_'+j:float(x.norm()) for j,x in v.items()})
    for pair in ('SL','LS','SS','LL'):record.update(alignment(v['C'+pair[0]],v['T'+pair[1]],pair))
    return record,held

if __name__=='__main__':
    start=time.monotonic()
    base.enforce_strict_fp32(1,label='CV10 fixed states')
    held=None
    records=[]
    for g in ['shared',*'RGWABCI']:
        for k in ([200000,250000] if g=='shared' else [275000,300000]):
            rec,held=inspect(g,k,held)
            print(g,k,rec['cos_SL'])
            records.append(rec)
    with open(ROOT/'analysis/m1_fixed.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    base.atomic_write_json(ROOT/'analysis/m1_timing.json',dict(fixed_seconds=time.monotonic()-start))
