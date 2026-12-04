"""Isolated stage-six paths, read-only inputs and design."""
import csv
import json
from pathlib import Path
import sys

OUT=Path(__file__).resolve().parent
PHYS=OUT.parent
PRE=PHYS/'stage5_mppi_and_critic_cal'
OLD=PHYS/'stage4_5_phys_bptt_mechanism'
sys.path.insert(0,str(PRE))
SEED=20261203
MODES=('A','B','C','D','D_pure')
KEYS=('success','safe_success','collision_rate','offroad_rate','episode_cost','initial_discounted_cost','ddr_episode_return','average_speed','route_completion','slow_frac','stopped_frac','actor_l2')
def read(p):return json.loads(p.read_text())
def write(p,d):
    import os
    tmp=p.with_suffix('.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.item())+'\n');tmp.replace(p)
def csvout(p,rows):
    with p.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def csvin(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def arms(h,dev,best=None):
    result=[('implicit','A',h)]
    choices=MODES if dev and h!=8 else ('A','D') if dev else ('A',best)
    return result+[(k,m,h) for k in ('P0','P1') for m in choices]
def tasks(phase):
    dev=phase=='dev'
    hlist=(3,5,8) if dev else read(OUT/'configs/frozen_best.json')['confirm_horizons']
    best=None if dev else read(OUT/'configs/frozen_best.json')['best']
    return [('actor','A',3)]+[v for h in hlist for v in arms(h,dev,best)]
def tag(k,m,h):return f'{k}_{m}_h{h}'
def group_list(phase):
    if phase=='confirm':return read(OUT/'confirm_512_manifest.json')['scenes']
    return read(OUT/'configs/cohorts.json')[phase]

