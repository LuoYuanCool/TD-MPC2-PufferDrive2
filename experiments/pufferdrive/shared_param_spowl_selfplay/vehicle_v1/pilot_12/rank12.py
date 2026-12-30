"""Score the existing dev probes on the same pre-action observation. No policy updates."""
import sys
import json
import numpy as np
import torch
from scenes12 import ROOT, OUT, VehicleEnv, EVAL_SEED, scenarios, load_model
from results12 import read, write
from rescue12 import OFFSETS
from diag11 import tdmath, cv12_model, integrate, load_for_eval, DDR_PARAMS_PATH, B_P

NAMES = ('control','decelerate','accelerate','steer_neg','steer_pos')


def observations(base,starts):
    rows=read(base/'cases.csv')
    trace=np.load(base/'trace.npz')['tape']
    directory,_=scenarios('dev')
    failed=[i for i,r in enumerate(rows) if int(r['outcome'])]
    panel={}
    for off in range(0,len(failed),48):
        ix=failed[off:off+48]
        ids=[int(rows[i]['map_id']) for i in ix]
        env=VehicleEnv(directory,len(ix),EVAL_SEED,1,map_ids=ids,evaluation=True,condition_mode='default',route='Global')
        try:
            live=np.ones(len(ix),bool)
            for t in range(90):
                if not live.any(): break
                x=env.actor_observations()[:,0]
                for j in np.flatnonzero(live):
                    key=(ids[j],t)
                    if key in starts:
                        panel[key]=(x[j].copy(),float(rows[ix[j]]['initial_distance']))
                a=np.zeros((len(ix),env.cap,2),np.float32)
                a[live,0]=trace[np.array(ix)[live],t,:2]
                out=env.step_all_agents(a,live)
                hit=out['events'][:,0]
                end=live & ((hit>0)|out['terminated'][:,0]|out['truncated'][:,0])
                for j in np.flatnonzero(end):
                    r=rows[ix[j]]
                    assert t+1==int(r['steps']) and (int(hit[j]) or 3)==int(r['outcome'])
                live &= ~end
            assert not live.any()
        finally:
            env.close()
    assert set(panel)==starts
    return panel


def scores(ag,reader,lam,x,amp,h):
    # All candidates use the same policy, noise-free feedback, and ensemble means.
    z=ag.model.encode(x,None).repeat_interleave(len(OFFSETS),dim=0)
    da=torch.as_tensor(OFFSETS,device=ag.device).repeat(len(x),1)
    amp=amp.repeat_interleave(len(OFFSETS),dim=0)
    valid=ag.before_deadline(z)
    steps=[]
    for j in range(h):
        a=(ag.model._pi(z)[:,:2].tanh()+da).clamp(-1,1)
        r,e=reader(z,a)
        z=ag.model.next(z,a,None)
        alive=ag.before_deadline(z)
        z=torch.where(alive,z,0.)
        steps.append((r,e,alive))
    def tail():
        a=ag.model._pi(z)[:,:2].tanh()
        values=ag.model.Q(z,a,None,return_type='all',detach=True)
        q=tdmath.two_hot_inv(values,ag.cfg).mean(0)
        goal=cv12_model.task_scores(ag,z,a)[0]
        p=cv12_model.safety_members(ag,z,a,detach=True)[0].mean(0)
        return q,goal,p
    d,g,p=integrate(steps,valid,valid,tail)
    utility=ag.scale(d+amp*g)-lam*p/B_P
    y=torch.cat((d,g,p,utility),-1).view(len(x),5,4)
    assert torch.isfinite(y).all()
    return y.cpu().numpy()


@torch.inference_mode()
def run(arm):
    base=OUT/arm
    branches=read(base/'branches.csv')
    controls=[r for r in branches if r['offset']=='control']
    assert all((r['original'],r['original_steps'])==(r['result'],r['steps']) for r in controls)
    panel=observations(base,{(int(r['map_id']),int(r['start'])) for r in controls})
    parent=ROOT/f'runs/s1/{arm[0]}/checkpoints/step-{int(arm[1:])*1000:08d}.pt'
    ag,ck=load_model(parent)
    reader=load_for_eval(ck['readout'],ag.device)
    lam=ck['pid_readings']['lambda_eff']
    params=json.loads(DDR_PARAMS_PATH.read_text())
    keys=list(panel)
    x=torch.as_tensor(np.stack([panel[k][0] for k in keys]),device=ag.device)
    distance=np.array([panel[k][1] for k in keys],np.float32)
    amp=torch.as_tensor(params['goal_weight']*np.clip((distance-2)/params['goal_ramp_m'],0,1),device=ag.device)[:,None]
    data={}
    for h in (3,10):
        y=scores(ag,reader,lam,x,amp,h)
        for key,a in zip(keys,y):data[key,h]=a
    output=[]
    for r in branches:
        if r['offset']=='control': continue
        k=int(r['map_id']),int(r['start'])
        j=NAMES.index(r['offset'])
        values={}
        for h in (3,10):
            a=data[k,h]
            for name,v in zip(['drive','goal','risk','utility'],a[j]-a[0]):
                values[f'{name}{h}']=v
        output.append(dict(**r,**values))
    write(base/'ranking.csv',output)
    print(arm,len(keys),'pre-action states, scored',len(output),'branches')


if __name__=='__main__':
    for arm in sys.argv[1:]:
        run(arm)
