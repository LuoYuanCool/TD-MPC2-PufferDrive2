"""Paired, offline H3 policy evaluation. Only real states past the 3rd step if both first lives are still clean."""
import sys
import json
import numpy as np
import torch
from rank12 import (ROOT, OUT, VehicleEnv, EVAL_SEED, scenarios, load_model, read, write, scores,
                    OFFSETS, NAMES, tdmath, cv12_model, integrate, load_for_eval, DDR_PARAMS_PATH, B_P)


def tail(ag,z):
    a=ag.model._pi(z)[:,:2].tanh()
    values=ag.model.Q(z,a,None,return_type='all',detach=True)
    q=tdmath.two_hot_inv(values,ag.cfg).mean(0)
    goal=cv12_model.task_scores(ag,z,a)[0]
    risk=cv12_model.safety_members(ag,z,a,detach=True)[0].mean(0)
    return q,goal,risk


def paired_batch(ag,reader,lam,amp,directory,rows,seq,starts):
    i0,t0=np.array(starts).T
    ix=i0.repeat(5)
    begin=t0.repeat(5)
    axis=np.tile(np.arange(5),len(starts))
    n=len(ix)
    ids=[int(rows[i]['map_id']) for i in ix]
    env=VehicleEnv(directory,n,EVAL_SEED,1,map_ids=ids,evaluation=True,condition_mode='default',route='Global')
    device=ag.device
    y=np.full(n,-1)
    tick=np.zeros(n,int)
    alive=np.ones(n,bool)
    changed=np.zeros(n)
    x0=np.zeros((len(starts),1126),np.float32)
    zs=torch.zeros((4,n,544),device=device)
    actions=torch.zeros((3,n,2),device=device)
    process=np.zeros(n,np.float64)
    full=np.zeros(n,np.float64)
    try:
        for t in range(90):
            if not alive.any():break
            age=t-begin
            a=np.zeros((n,env.cap,2),np.float32)
            past=alive & (age<0)
            a[past,0]=seq[ix[past],t]
            now=alive & (age>=0)
            if now.any():
                x=env.actor_observations()[:,0]
                base=t0==t
                x0[base]=x[::5][base]
                z=ag.model.encode(torch.as_tensor(x[now],device=device),None)
                a[now,0]=ag.model._pi(z)[:,:2].tanh().cpu().numpy()
                change=now & (age<3)
                u=a[change,0]
                a[change,0]=np.clip(u+OFFSETS[axis[change]],-1,1)
                changed[change]+=np.abs(a[change,0]-u).sum(1)
                subset=now & (age<=3)
                zs[age[subset],np.flatnonzero(subset)]=z[age[now]<=3]
                actions[age[change],np.flatnonzero(change)]=torch.as_tensor(a[change,0],device=device)
            out=env.step_all_agents(a,alive)
            hit=out['events'][:,0]
            done=alive & (out['terminated'][:,0]|out['truncated'][:,0])
            first=alive & (y<0) & ((hit>0)|done)
            assert not np.any(first & past)
            y[first]=np.where(hit[first]>0,hit[first],np.where(out['reached'][first,0],0,3))
            tick[first]=t+1
            rr=(out['rewards_ddr']-out['reward_terms']['goal'])[:,0]
            scaled=rr[now]*.95**age[now]
            full[now]+=scaled
            process[now]+=scaled*(age[now]<3)
            alive &= ~done
    finally:
        env.close()
    assert not alive.any() and (y>=0).all()
    for j in range(0,n,5):
        ref=rows[ix[j]]
        assert (y[j],tick[j])==(int(ref['outcome']),int(ref['steps'])),(ids[j],begin[j],y[j],tick[j],ref['outcome'],ref['steps'])
    valid=tick>begin+3
    amp0=torch.as_tensor(amp[i0],device=device)[:,None]
    scale=amp0.repeat_interleave(5,0)
    def pack(d,g,p):
        return torch.cat((d,g,p,ag.scale(d+scale*g)-lam*p/B_P),-1).cpu().numpy()
    imagined=scores(ag,reader,lam,torch.as_tensor(x0,device=device),amp0,3).reshape(n,4)
    ones=torch.ones((n,1),device=device,dtype=torch.bool)
    def forward(states):
        steps=[(*reader(states[j],actions[j]),ones) for j in range(3)]
        return pack(*integrate(steps,ones,ones,lambda:tail(ag,states[3])))
    # Clamp the imagined rollout to the same physical sequence of actions.
    wm=[zs[0]]
    for a in actions:wm.append(ag.model.next(wm[-1],a,None))
    forced=forward(wm)
    encoded=forward(zs)
    q,g,p=tail(ag,zs[3])
    tensor=lambda v:torch.as_tensor(v,dtype=torch.float32,device=device)[:,None]
    real=pack(tensor(process)+.95**3*q,.99**3*g,p)
    mc=pack(tensor(full),tensor((y==0)*.99**(tick-begin-1)),tensor((y==1)|(y==2)))
    estimates=dict(imagined=imagined,forced=forced,encoded=encoded,observed=real,realized=mc)
    for arr in estimates.values():assert np.isfinite(arr).all()
    for j in np.flatnonzero(axis):
        r=rows[ix[j]]
        b=j-axis[j]
        row=dict(map_id=ids[j],scenario_id=r['scenario_id'],track_id=r['track_id'],initial_distance=r['initial_distance'],
                 bearing_deg=r['bearing_deg'],start=begin[j],offset=NAMES[axis[j]],abs_change=changed[j],
                 original=y[b],result=y[j],original_steps=tick[b],steps=tick[j],both_live=int(valid[j] and valid[b]))
        for tag,arr in estimates.items():
            if not row['both_live'] and tag not in ('imagined','realized'):continue
            for name,v in zip(['drive','arrival','risk','utility'],arr[j]-arr[b]):row[tag+'_'+name]=v
        yield row


@torch.inference_mode()
def run(arm,limit):
    base=OUT/arm
    dest=base/'factor.csv'
    assert not dest.exists()
    rows=read(base/'cases.csv')
    directory,cases=scenarios('dev')
    assert all(r['scenario_id']==s['scenario_id'] for r,s in zip(rows,cases))
    seq=np.load(base/'trace.npz')['tape'][:,:,:2]
    params=json.loads(DDR_PARAMS_PATH.read_text())
    d=np.array([r['initial_distance'] for r in rows],np.float32)
    amp=params['goal_weight']*np.clip((d-2)/params['goal_ramp_m'],0,1)
    starts=[(i,0) for i in range(len(rows))]
    index={r['map_id']:i for i,r in enumerate(rows)}
    starts.extend((index[r['map_id']],int(r['start'])) for r in read(base/'branches.csv') if r['offset']=='control' and int(r['start'])>0)
    starts.sort(key=lambda x:x[1])
    if limit:starts=starts[:12]+starts[-12:]
    ag,ck=load_model(ROOT/f'runs/s1/{arm[0]}/checkpoints/step-{int(arm[1:])*1000:08d}.pt')
    reader=load_for_eval(ck['readout'],ag.device)
    results=[]
    for j in range(0,len(starts),24):
        results.extend(paired_batch(ag,reader,ck['pid_readings']['lambda_eff'],amp,directory,rows,seq,starts[j:j+24]))
        if j%240==0:print(arm,j,len(starts))
    # Same fields for censored outcomes, with blanks for unavailable third states.
    keys=max(results,key=len).keys()
    if not limit:write(dest,[{k:r.get(k,'') for k in keys} for r in results])
    print(arm,'pairs',len(results),'both clean',sum(r['both_live'] for r in results))


if __name__=='__main__':
    for name in sys.argv[1:]:
        if name!='--smoke':run(name,'--smoke' in sys.argv)
