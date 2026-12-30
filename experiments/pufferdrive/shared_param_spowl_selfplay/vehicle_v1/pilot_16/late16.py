"""Read-only dev factorial diagnostic within one run. No training or checkpoint exports."""
import os
import sys
from pathlib import Path
import csv
import torch

group, mode = sys.argv[1:]
assert group in ('A','B') and mode in ('dev', 'devself')
os.environ['P11_WOMD'] = '1' if mode == 'dev' else '0'
root = Path(__file__).resolve().parent
import model11
from C_v11.readout import load_for_eval
from eval16 import scenarios, rollout, save
model11.ROOT = root
model11.env._private_bridge.__globals__['BUILD'] = root/'cache'
run = root/'runs/s1'/group
dest = root/'runs/late16'/group/mode
dest.mkdir(exist_ok=True, parents=True)
folder, maps = scenarios('dev')
batch = 48 if mode == 'dev' else 16
models = {}
for k in (250,300):
    ag, ck = model11.load_model(run/f'checkpoints/step-{k*1000:08d}.pt')
    models[k] = (ag,load_for_eval(ck['readout'],ag.device),ag.model._pi)
    assert ck['gradient_updates'] == k*1000

def evaluate(encoder, actor, cases):
    ag, read, _ = models[encoder]
    ag.model._pi = models[actor][2]
    results = []
    for i in range(0,len(cases),batch):
        rows = rollout(ag,read,False,folder,cases[i:i+batch],mode=='devself')
        for row in rows:
            if row['is_sdc']:
                results.append({k:row[k] for k in ('map_id','scenario_id','track_id','initial_distance','bearing_deg','outcome','steps','sat_accel','sat_steer')})
    return results

for k in (250,300):
    with (run/f'eval/{k*1000}/{mode}.csv').open() as f:
        original = list(csv.DictReader(f))
    check = evaluate(k,k,maps[:batch])
    assert len(check)==batch
    assert all(all(str(row[k])==ref[k] for k in ('map_id','scenario_id','track_id','outcome','steps')) for row,ref in zip(check,original))
    print('original verified',k,batch)
for e,pi in [(250,300),(300,250)]:
    result = evaluate(e,pi,maps)
    assert len(result)==len(maps)
    save(dest/f'e{e}_pi{pi}.csv',result)
