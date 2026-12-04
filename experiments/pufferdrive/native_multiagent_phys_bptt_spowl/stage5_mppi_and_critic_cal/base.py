"""Paths and immutable C-stage experiment protocol."""
from pathlib import Path
import json
import sys
import numpy as np

OUT=Path(__file__).resolve().parent
PHYS=OUT.parent
OLD=PHYS/'stage4_5_phys_bptt_mechanism'
sys.path.insert(0,str(PHYS/'stage4_terminal_bootstrap'))
from setup4 import read,save,modules,agent_and_partner,SPOWL
CFG=read(OUT/'configs/protocol.json')
CAL=OUT/'checkpoints/spowl_10m_critic_calibrated.pt'

def load_models(cal=False):
    import torch
    agent,net,state,_=agent_and_partner()
    del state
    if cal:
        ck=torch.load(CAL,map_location=agent.device,weights_only=True)
        agent.model.load_state_dict(ck['model'])
    agent.model.eval()
    agent.model.requires_grad_(False)
    net.requires_grad_(False)
    return agent,net

def null_review():
    affected=[]
    for path in sorted((OLD/'cache').glob('native_a_??_offset_*.json')):
        d=read(path)
        n=d['check']['zero_mixed_batch_outcome_discrepancies']
        if n:
            candidates=[{k:r[k] for k in ('scenario_id','target_track_id','state_id','tick','method','target','delta','actual_plus_l2','actual_minus_l2')} for r in d['rows'] if not r['executable']]
            affected.append(dict(file=path.name,count=n,baseline_reproduced=d['check']['repeated_baseline_exact'],candidates=candidates))
    save(OUT/'results/null_interventions.json',dict(count=sum(s['count'] for s in affected),shards=affected,raw_outcome_magnitudes=None,interpretation='Native batch returns differed despite identical actions. Archival writer replaced null results with the matched control; original magnitudes and exact row assignment within ambiguous shards cannot be recovered. Repeated same-size baseline controls agree. Floating point vs subsequent trajectory divergence cannot be distinguished.'))

if __name__=='__main__':
    null_review()

