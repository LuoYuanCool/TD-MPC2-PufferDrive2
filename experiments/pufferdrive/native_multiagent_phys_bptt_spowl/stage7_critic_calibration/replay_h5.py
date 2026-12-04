"""Replay the two historical entry points without writing into their source directories."""
from pathlib import Path
import argparse
import json
import os
import sys
import numpy as np
import torch

OUT=Path(__file__).resolve().parent
S6=OUT.parent/'stage6_hybrid_phys_mppi'
sys.path.insert(0,str(S6))
import evaluate6 as six
import closed_loop as five
from base import load_models
from planner import install
from hybrid import setup

def run(stage,kind,offsets,repeat):
    agent,net=load_models(False)
    torch.set_float32_matmul_precision('high')
    if stage==5: install(agent,kind,True,5)
    else: setup(agent,kind,'A',5)
    original=agent._plan_spowl
    pool=six.group_list('history')
    target=OUT/'stage6_1'/f'replay{stage}_{kind}_{repeat}'
    target.mkdir(exist_ok=True)
    print('stage',stage,kind,'threads',agent.cfg.drive_workers,'device',torch.cuda.get_device_properties(0).name,flush=True)
    for offset in offsets:
        path=target/f'{offset:03d}.json'
        trace=path.with_suffix('.npz' if stage==5 else '.trace.npz')
        if trace.exists() and path.exists():continue
        actions=[]; observations=[]; positions=[]
        def plan(x,*args):
            before=torch.cuda._get_rng_state_offset()
            v=original(x,*args)
            positions.append([before,torch.cuda._get_rng_state_offset()])
            actions.append(v[0].detach().cpu().numpy().copy())
            observations.append(x.detach().cpu().numpy().copy())
            return v
        agent._plan_spowl=plan
        group=pool[offset:offset+16]
        if stage==5:
            rows=five.group(agent,net,'pre',kind,5,offset,[r['map_id'] for r in group])
            # Keep original per-step telemetry, including executed longitudinal control.
            six.write(path,rows)
        else: six.evaluate(agent,net,'history',group,kind,'A',5,offset,path)
        tmp=target/f'{offset:03d}.tmp'
        with tmp.open('wb') as f:np.savez_compressed(f,actions=actions,obs=observations,rng_offsets=positions,scenario_id=[r['scenario_id'] for r in group])
        os.replace(tmp,trace)
        print(stage,kind,offset,len(actions),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',type=int);p.add_argument('kind');p.add_argument('offsets',nargs='+',type=int);p.add_argument('--repeat',type=int,default=0)
    a=p.parse_args();run(a.stage,a.kind,a.offsets,a.repeat)
