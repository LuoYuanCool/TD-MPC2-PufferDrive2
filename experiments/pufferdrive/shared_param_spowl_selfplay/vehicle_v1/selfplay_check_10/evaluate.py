"""Frozen Pilot10 policy evaluation using the Pilot11 first-event self-play protocol."""
import hashlib
import json
import os
import sys
import torch
from pathlib import Path

root=Path(__file__).resolve().parent
os.environ['P11_WOMD']='0'
from frozen import I, P350, get_model, model11
from eval11 import scenarios, rollout, save
model11.env._private_bridge.__globals__['BUILD']=root/'cache'
seed=int(sys.argv[1])
agent=get_model('I'+str(seed))
def evaluate(name,split):
    ck=I/name/'actor.pt'
    state=torch.load(ck,map_location='cpu',weights_only=True)
    assert state['step']==2560 and state['seed']==seed
    assert state['parent_id']==hashlib.sha256(P350.read_bytes()).hexdigest()
    assert hashlib.sha256(ck.read_bytes()).hexdigest()==json.loads((ck.parent/'done.json').read_text())['actor']
    agent.model._pi.load_state_dict({k[4:]:v for k,v in state['head'].items()})
    assert not agent.model.training and not torch.backends.cuda.matmul.allow_tf32
    directory,cases=scenarios(split)
    folder=root/'out'/name
    folder.mkdir(exist_ok=True)
    rows=[]
    for i in range(0,len(cases),16):
        rows.extend(rollout(agent,False,directory,cases[i:i+16],True))
        if (i+16)%256==0:print(name,split,i+16,len(cases),flush=True)
    target=[r for r in rows if r['is_sdc'] and r['initial_distance']>=2]
    assert len(target)==(736 if split=='self' else 3072)
    assert len({(r['scenario_id'],r['track_id']) for r in rows})==len(rows)
    if split=='self':assert len(rows)==4511
    save(folder/(split+'_all.csv'),rows)
    save(folder/(split+'.csv'),target)

for job in sys.argv[2:]:
    arm,split=job.split('/')
    evaluate(arm+str(seed),split)
