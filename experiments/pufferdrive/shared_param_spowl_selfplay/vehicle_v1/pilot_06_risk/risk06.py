"""Evaluate the trained raw risk function. No changes to actions or the simulator."""
import csv
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent


class Risk:
    def __init__(self,agent,checkpoint):
        from C_v11.readout import load_for_eval
        self.ag=agent
        self.read=load_for_eval(checkpoint['readout'], agent.device)

    @torch.no_grad()
    def scores(self, obs, action):
        def risk(z,a):
            return self.ag.predictions(z,a,'cost_values')[...,0].sigmoid().mean(0)
        model=self.ag.model
        z=model.encode(torch.as_tensor(obs, device=self.ag.device),None)
        a=torch.as_tensor(action,dtype=torch.float32,device=self.ag.device)
        start=risk(z,a)
        p=torch.zeros_like(start)
        survival=torch.ones_like(start)
        for _ in range(3):
            e=self.read(z,a)[1]
            p+=survival*e[:,2:].sum(-1)
            z=model.next(z,a,None)
            survival*=e[:,0]*self.ag.before_deadline(z).squeeze(-1)
            a=model._pi(z).chunk(2,dim=-1)[0].tanh()
        return torch.stack([start,p,p+survival*risk(z,a)],1).cpu().tolist()

    def pairs(self,old,cfg):
        # Reuse the 14 informative pairs from the existing 350K raw experiment.
        with (ROOT/'heldout_pairs.csv').open() as f:
            rows=list(csv.DictReader(f))
        ids=list(dict.fromkeys(int(r['map_id']) for r in rows))
        state={}
        for cohort in old.SETS:
            path=old.ROOT/'eval/ego/350000'/cohort/'raw'
            with (path/'vehicles.csv').open() as f:
                lines=list(csv.DictReader(f))
            with np.load(path/'samples.npz') as data:
                idx,actions=data['vehicle_idx'],data['action']
                for i,r in enumerate(lines):
                    mid=int(r['map_id'])
                    if mid not in ids:
                        continue
                    prefix=actions[idx==i]
                    ticks={int(q['tick']) for q in rows if int(q['map_id'])==mid}
                    env=old.env05.VehicleEnv(cfg.drive_validation_dir,1,old.EVAL_SEED,1,
                        map_ids=[mid],evaluation=True,condition_mode='default',route='Global')
                    try:
                        for t in range(max(ticks)+1):
                            if t in ticks:
                                state[mid,t]=env.actor_observations()[0,0].copy()
                            if t<max(ticks):
                                a=np.zeros((1,env.cap,2),np.float32)
                                a[0,0]=prefix[t]
                                env.step_all_agents(a,np.ones(1,bool))
                    finally:
                        env.close()
        x=np.stack([state[int(r['map_id']),int(r['tick'])] for r in rows])
        a=np.array([[r['a_long'],r['a_steer']] for r in rows],np.float32)
        for r,s in zip(rows,self.scores(x,a)):
            r.update(P=s[0],H3=s[1],H3_P=s[2])
        return rows
