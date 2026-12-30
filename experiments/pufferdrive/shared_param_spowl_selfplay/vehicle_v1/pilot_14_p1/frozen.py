"""Shared, read-only inference. One native traffic mode per process."""
import os, csv, hashlib
from pathlib import Path
import torch
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out'
V=ROOT.parent
os.environ.setdefault('P11_WOMD','1')
from model13 import load_model, model11
from model11 import VehicleEnv
from common_sp import EVAL_SEED
from eval11 import scenarios
model11.env._private_bridge.__globals__['BUILD']=ROOT/'cache'
P350=V/'pilot_05_ego/R0-LR/checkpoints/inference-ema-00350000.pt'
DT=V/'pilot_12/runs/s1/D'
CT=V/'pilot_13/runs/s1/C'
I=V/'pilot_10_retention'

def get_model(name):
    old=name[0] in 'PI'
    step=300000 if old else int(name[1:])*1000
    ag,ck=load_model((CT if name.startswith('C') else DT)/f'checkpoints/step-{step:08d}.pt')
    assert not ck['spec']['gru'] and not ag.model.training and ck['gradient_updates']==step
    if old:
        # Only the common architecture is used. No D value is queried on P/I.
        w=torch.load(P350,weights_only=True,map_location='cpu',mmap=True)['model']
        ag.model._encoder.load_state_dict({k[9:]:v for k,v in w.items() if k.startswith('_encoder.')})
        if name.startswith('I'):
            head=torch.load(I/name/'actor.pt',weights_only=True,map_location='cpu',mmap=True)
            assert head['parent_id']==hashlib.sha256(P350.read_bytes()).hexdigest() and head['step']==2560
            w=head['head']
        ag.model._pi.load_state_dict({k[4:]:v for k,v in w.items() if k.startswith('_pi.')})
        if name=='P350':
            # 350K was originally scored by sim09 on CPU. The GPU shifts
            # arrival by one tick on development scene 5612.
            ag.model._encoder.cpu()
            ag.model._pi.cpu()
            ag.device=torch.device('cpu')
    return ag

def reference(name):
    path=(V/'pilot_09_policy/A' if name=='P350' else I/name if name[0]=='I' else
          (CT if name[0]=='C' else DT)/'eval'/str(int(name[1:])*1000))
    with (path/'dev.csv').open() as f:
        return list(csv.DictReader(f))

def environment(rows,directory):
    ids=[int(r['map_id']) for r in rows]
    env=VehicleEnv(directory,len(ids),EVAL_SEED,1,map_ids=ids,evaluation=True,condition_mode='default',route='Global')
    for j,r in enumerate(rows):
        m=env.identity(j)
        assert m['target_is_sdc'] and (m['map_id'],m['scenario_id'],m['target_track_id'])==(ids[j],r['scenario_id'],int(r['track_id']))
    return env

@torch.inference_mode()
def policy(ag,x):
    return ag.model._pi(ag.model.encode(torch.as_tensor(x,device=ag.device),None))[...,:2].tanh().cpu().numpy()
