"""Frozen first-incident predictions, same H=3 prefix, same action and outcome."""
import os, sys
from pathlib import Path
import csv
import numpy as np
import torch
mode = sys.argv[1]
assert mode in ('dev','devself')
os.environ['P11_WOMD'] = '1' if mode == 'dev' else '0'
root = Path(__file__).resolve().parent
import model11
from model11 import VehicleEnv
from common_sp import EVAL_SEED
from C_v11.readout import load_for_eval
from learner12 import task_scores, safety_members
from eval16 import scenarios
model11.ROOT=root
model11.env._private_bridge.__globals__['BUILD']=root/'cache'
folder, cases = scenarios('dev')
batch = 48 if mode=='dev' else 16

@torch.inference_mode()
def measure(ag,read,obs,target):
    z = ag.model.encode(torch.as_tensor(obs,device=ag.device),None)
    pi = lambda z: ag.model._pi(z).chunk(2,-1)[0].tanh()
    a = pi(z)
    initial = safety_members(ag,z,a,detach=True)[0].mean(0)
    q0 = task_scores(ag,z,a)[2][:,90:92].sum(1,keepdim=True)
    w = ag.before_deadline(z).float()
    r = g = torch.zeros_like(w)
    for _ in range(3):
        pn,pg,pc,pb=read(z,a)[1].split(1,-1)
        r = r + w*(pc+pb)
        g = g + w*pg
        z = ag.model.next(z,a,None)
        w = w*pn*ag.before_deadline(z)
        a = pi(z)
    p = safety_members(ag,z,a,detach=True)[0].mean(0)
    _,goal,dist = task_scores(ag,z,a)
    pp = r+w*p
    pt = r+w*dist[:,90:92].sum(1,keepdim=True)
    gg = g+w*goal
    late = w*dist[:,92:93]
    torch.testing.assert_close(pt+gg+late,torch.ones_like(pt),rtol=0,atol=2e-6)
    return torch.cat((initial,q0,pp,pt,gg,late),-1).cpu().numpy()[target]

batches = []
for i in range(0,len(cases),batch):
    sub=cases[i:i+batch]
    env=VehicleEnv(folder,len(sub),EVAL_SEED,1,map_ids=[int(r['map_id']) for r in sub],
                   evaluation=True,condition_mode='default',route='Global')
    try:
        active=env.active_mask.astype(bool)
        target=np.zeros_like(active)
        target[np.arange(len(sub)),env.targets]=True
        assert (active[target]).all()
        batches.append((env.actor_observations()[active].copy(),target[active]))
    finally:
        env.close()
out=[]
for arm in ('A','B'):
    run=root/'runs/s1'/arm
    for k in (150000,200000,250000,300000):
        ag,ck=model11.load_model(run/f'checkpoints/step-{k:08d}.pt')
        read=load_for_eval(ck['readout'],ag.device)
        preds=np.concatenate([measure(ag,read,x,t) for x,t in batches])
        with (run/f'eval/{k}/{mode}.csv').open() as f:
            refs=list(csv.DictReader(f))
        assert len(preds)==len(refs)==len(cases)
        np.testing.assert_allclose(preds[:,[0,2,4]],np.array([[float(row[c]) for c in ('p0','risk','goal')] for row in refs]),rtol=0,atol=2e-6)
        for src,row,v in zip(cases,refs,preds):
            assert all(row[key]==src[key] for key in ('map_id','scenario_id','track_id'))
            out.append(dict(arm=arm,step=k,**row,task0=v[1],taskrisk=v[3],tasktimeout=v[5]))
        print('reproduced',mode,arm,k)
        del ag,read,ck
with (root/'runs/late16'/f'heads_{mode}.csv').open('x',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
