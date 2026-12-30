"""Offline substitution, for plans that actually survived through the requested horizon."""
from score07 import load,pi,heads,ROOT,load_for_eval,B_P
import numpy as np
import torch
from common import math as tdmath
import csv

@torch.no_grad()
def forecast(obs,actions,amp):
    n,h=actions.shape[:2]
    z=ag.model.encode(obs.flatten(0,1),None).reshape(n,h+1,-1)
    dr,ev=read(z[:,:h],actions)
    p=ev[:,:,0]
    surv=p.cumprod(1)
    mass=torch.cat((torch.ones_like(p[:,:1]),surv),1)
    risk=(mass[:,:h]*ev[:,:,2:].sum(2)).sum(1)
    goal=(mass[:,:h]*ev[:,:,1]).sum(1)
    disc=torch.arange(h,device=ag.device)
    task=(mass[:,:h]*ev[:,:,1]*.99**disc).sum(1)
    driveW=(p+ev[:,:,2]).cumprod(1)
    drive=(torch.cat([torch.ones_like(p[:,:1]),driveW[:,:-1]],1)*.95**disc*dr.squeeze(-1)).sum(1)
    tail=z[:,h]
    a=pi(ag,tail)
    pp,ss,sg,_=heads(ag,tail,a)
    q=tdmath.two_hot_inv(ag.model.Q(tail,a,None,return_type='all'),ag.cfg).mean(0).flatten()
    process=drive+(.95**h)*driveW[:,-1]*q
    task=amp*(task+(.99**h)*mass[:,h]*sg)
    jp=risk+mass[:,h]*pp
    js=goal+mass[:,h]*ss
    scale=ag.scale(process+task)
    combo=scale-lam*jp/B_P
    return torch.stack([risk,goal,pp,ss,jp,js,process,task,scale,combo],1).cpu().numpy()

with (ROOT/'cases.csv').open() as f:
    amp={int(b['map_id']):1.5*np.clip((float(b['distance_m'])-2)/8,0.,1.) for b in csv.DictReader(f)}
ag,_,saved=load('ema')
read=load_for_eval(saved['readout'],ag.device)
lam=float(saved['pid_readings']['lambda_eff'])
files=sorted((ROOT/'batches').glob('[0-9]*.npz'))
with (ROOT/'substitute.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['mid','t','h','j','obs_window','obs_arrive','obs_tailP','obs_tailS','obs_risk','obs_safe','obs_process','obs_task','obs_reward','obs_combo'])
    num=0
    for i in range(0,len(files),4):
        buf=[]
        for file in files[i:i+4]:
            with np.load(file) as a: buf.append(dict(a))
        rows={k:np.concatenate([x[k] for x in buf]) for k in ['mid','t','h','j','end','obs','act']}
        for h in (3,10):
            pick=(rows['h']==h)&((rows['end']-rows['t'])>h)
            if not pick.any():continue
            x=rows['obs'][pick,:h+1]
            a=rows['act'][pick,:h]
            amps=np.array([amp[m] for m in rows['mid'][pick]],np.float32)
            out=forecast(*(torch.as_tensor(q,device=ag.device) for q in (x,a,amps)))
            w.writerows(zip(*(rows[k][pick] for k in ('mid','t','h','j')),*out.T))
            num+=len(out)
print('alive pairs input rows',num)
