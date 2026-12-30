"""Pre-action scores and an offline diagnostic that substitutes observed successor states."""
import sys,csv
import numpy as np
import torch
from roll07 import ROOT,load,cases,candidates
from pilot_model import task_scores, B_P
from C_v11.readout import load_for_eval
from common import math as tdmath

def pi(ag,z):
    return ag.model._pi(z).chunk(2,-1)[0].tanh()
def heads(ag,z,a):
    p=ag.predictions(z,a,'cost_values')[...,0].sigmoid().mean(0)
    sg,s,q=task_scores(ag,z,a)
    return p,s.flatten(),sg.flatten(),q[:,90:92].sum(1)

@torch.no_grad()
def score(ag,read,lam,obs,actions,h,amp,duration,check):
    z=ag.model.encode(obs[:,0],None)
    p,s,g,pt= heads(ag,z,actions[:,0])
    out=dict(P=p,S=s,taskrisk=pt)
    # 1-step interventions switch back to the model policy at t+1.
    # Longer interventions use the fixed action prefix. Only the 10-step cohort uses extended rollouts.
    w=torch.ones_like(p)
    u=w
    goal=cost=drive=gdisc=torch.zeros_like(w)
    for i in range(10):
        if i==3 and not (h==10).any(): break
        a=actions[:,i]
        if i>0:
            a=torch.where((h>i)[:,None],a,pi(ag,z))
        dr,ev=read(z,a)
        cost=cost+w*ev[:,2:].sum(-1)
        goal=goal+w*ev[:,1]
        gdisc=gdisc+(.99**i)*w*ev[:,1]
        drive=drive+(.95**i)*u*dr.flatten()
        z=ag.model.next(z,a,None)
        alive=ag.before_deadline(z)
        w=w*ev[:,0]*alive.flatten()
        u=u*(ev[:,0]+ev[:,2])*alive.flatten()
        z=torch.where(alive,z,0.)
        if i+1 not in (3,10): continue
        k=i+1
        a=pi(ag,z)
        pp,ss,gg,_=heads(ag,z,a)
        q=tdmath.two_hot_inv(ag.model.Q(z,a,None,return_type='all'),ag.cfg).mean(0).flatten()
        risk=cost+w*pp
        safe=goal+w*ss
        process=drive+(.95**k)*u*q
        task=amp*(gdisc+(.99**k)*w*gg)
        reward=ag.scale(process+task)
        combined=reward-lam*risk/B_P
        # The observed states are retrospective and never used to select interventions.
        ok=duration>k
        actual=ag.model.encode(obs[:,k],None)
        rp,rs,_,_=heads(ag,actual,pi(ag,actual))
        items=dict(risk=risk,safe=safe,window=cost,arrive=goal,tailP=pp,tailS=ss,
                   realP=rp.masked_fill(~ok,float('nan')),realS=rs.masked_fill(~ok,float('nan')),
                   process=process,task=task,reward=reward,combo=combined)
        if k==3:
            out.update(items)
            if check:
                from planner02 import Planner
                for n in [1,3]:
                    mask=h==n
                    if not mask.any():continue
                    ref=Planner(ag,read).evaluate(obs[mask,0],actions[mask,:n],amp[mask])
                    for name,val in [('jp',risk),('r_score',reward),('window',cost)]:
                        np.testing.assert_allclose(ref[name],val[mask].cpu().numpy(),atol=2e-5,rtol=1e-4)
        else:
            for key,value in items.items():
                out[key]=torch.where(h==10,value,out[key])
    return {key:val.cpu().numpy() for key,val in out.items()}

def table(files,models,metadata,check=False):
    chunks=[]
    for path in files:
        with np.load(path) as a: chunks.append(dict(a))
    batch={k:np.concatenate([b[k] for b in chunks]) for k in chunks[0]}
    mid,t,h,j=(batch[k] for k in ('mid','t','h','j'))
    # Score the entire predeclared intervention even if the simulator terminated early.
    for start in np.flatnonzero(j==0):
        m,b,n=mid[start],t[start],h[start]
        pool=candidates(metadata[m][1][b:],n)
        assert [a for a,_ in pool]==list(j[start:start+len(pool)])
        batch['act'][start:start+len(pool),:n]=np.stack([a for _,a in pool])
    actual=batch['end']-t
    rec={k:batch[k] for k in ('mid','t','h','j','y','end','closest','err')}
    rec.update(original=np.array([metadata[m][0] for m in mid]),
               length=np.array([len(metadata[m][1]) for m in mid]),
               accel=batch['act'][:,0,0],steer=batch['act'][:,0,1])
    for mode,(ag,read,lam) in models.items():
        amp=np.array([1.5*np.clip((distance[m]-2.)/8.,0.,1.) for m in mid],np.float32)
        inputs=[torch.as_tensor(x,device=ag.device) for x in (batch['obs'],batch['act'],h,amp,actual)]
        scores=score(ag,read,lam,*inputs,check)
        rec.update({mode+'_'+key:v for key,v in scores.items()})
    return rec

if __name__=='__main__':
    metadata=cases()
    with (ROOT/'cases.csv').open() as f:
        distance={int(r['map_id']):float(r['distance_m']) for r in csv.DictReader(f)}
    models={}
    for mode in ('ema','raw'):
        ag,_,saved=load(mode)
        lam=float(saved['pid_readings']['lambda_eff'])
        print(mode,'lambda',lam,'scale',float(ag.scale.value))
        models[mode]=(ag,load_for_eval(saved['readout'],ag.device),lam)
    smoke='--smoke' in sys.argv
    files=sorted((ROOT/'batches').glob('[0-9]*.npz'))
    if smoke:files=files[:2]
    else:assert len(files)==262
    name='smoke.csv' if smoke else 'scores.csv'
    with (ROOT/name).open('w',newline='') as f:
        count=0
        for start in range(0,len(files),6):
            rows=table(files[start:start+6],models,metadata,check=start==0)
            if start==0:
                w=csv.writer(f)
                w.writerow(rows)
            w.writerows(zip(*rows.values()))
            count+=len(rows['mid'])
            if start%30==0: print('scored',count)
    print('done',count)
