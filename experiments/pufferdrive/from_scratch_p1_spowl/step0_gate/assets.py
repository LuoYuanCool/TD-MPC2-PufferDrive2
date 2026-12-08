"""Resolve Step 0 assets and build random, in-memory diagnostic models."""
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import csv
import json
import os
import sys

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
EXPERIMENTS = OUT.parent.parent
PHYS = EXPERIMENTS/'native_multiagent_phys_bptt_spowl'
SPOWL = EXPERIMENTS/'native_multiagent_spowl_ddr_v1_struct_enc_10m'
STAGE1 = PHYS/'stage1_partner_dynamics'
REPLAY = SPOWL/'checkpoints/resume.pt'
PARTNER = STAGE1/'checkpoints/P1_h1_drop15.pt'
SEED = 20261205

sys.path.insert(0,str(PHYS/'stage4_terminal_bootstrap'))
from setup4 import modules
modules()
from experiment_io import physical
from spowl_agent import StructuredSPOWL, configuration, layout_for_loading
from train_offline import parameters
from replay4 import history_np


def read(path):
    return json.loads(path.read_text())


def write(name,data):
    path = OUT/name
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda v:v.item())+'\n')
    tmp.replace(path)


def audit_cache():
    repo = EXPERIMENTS.parents[1]
    for k in ('TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','TMPDIR'):
        p = Path(os.environ[k]).resolve()
        assert p.exists() and not p.is_relative_to(repo),(k,p)


def saved_replay():
    saved = torch.load(REPLAY,mmap=True,map_location='cpu',weights_only=False)
    assert saved['step']==saved['updates']==10_000_000
    return saved


def master_agent(saved,h):
    cfg,safety = configuration()
    assert cfg.log_std_min==-10 and cfg.entropy_coef==1e-4
    assert abs(safety['cost_limit']-.2987392118)<1e-9 and safety['cost_discount']==.997
    cfg.horizon,cfg.compile = h,False
    torch.manual_seed(SEED)
    agent = StructuredSPOWL(cfg,layout_for_loading(saved['native_layout']),safety)
    assert agent.discount==.95
    agent.model.eval()
    return agent


def frozen_partner(device):
    state = torch.load(PARTNER,map_location='cpu',weights_only=True)
    model = parameters('P1_h1_drop15')
    model.load_state_dict(state['model'])
    return model.to(device).requires_grad_(False).eval()


def physical_model(device):
    return physical(read(PHYS/'configs/calibrated_phys_params.json'),device)


def replay_source(saved):
    return saved['buffer']['_storage']['_storage']


def draw(saved,n=8192,h=5):
    initial,length = np.asarray(saved['episode_boundaries'],dtype=np.int64).T
    total = saved['total_replay_rows']
    cap = saved['buffer']['_storage']['_len']
    end = initial+length
    left = np.maximum(initial+1,total-cap+1)
    use = end-left>h
    left,end = left[use],end[use]
    rng = np.random.default_rng(SEED)
    selections = rng.integers(len(left),size=n)
    start = rng.integers(left[selections],end[selections]-h)
    ids = (start[:,None]+np.arange(h+1))%cap
    buf = replay_source(saved)
    result = {k:buf[k][ids].numpy() for k in ['obs','action','reward','event','terminated','truncated','episode']}
    result['index'] = start
    past = buf['obs'][(start-1)%cap].numpy()
    result['previous'] = result['action'][:,0].copy()
    result['has_previous'] = np.ones(n,dtype=bool)
    result['history'],result['has'] = history_np(past,result['obs'][:,0],result['previous'],result['has_previous'])
    assert np.all(result['episode']==result['episode'][:,:1])
    assert np.isfinite(result['action']).all() and not np.any(result['terminated'][:,1:-1])
    return result


def matches(saved,replay):
    flags = replay['terminated'][:,1:].astype(bool)
    trunc = replay['truncated'][:,1:].astype(bool)
    ep = replay['episode'][:,1:]
    wanted = set(ep[flags|trunc].astype(int))
    indexed = {}
    all_scenes = {}
    need = set(replay['episode'][:,0].astype(int))
    with (SPOWL/'logs/episodes.jsonl').open() as fh:
        for line in fh:
            row = json.loads(line)
            i = row['replay_episode']
            if i in need:
                all_scenes[i] = row['scenario_id']
            if i in wanted:
                indexed[i] = row
    assert len(all_scenes)==len(need) and len(indexed)==len(wanted)
    reached = np.array([bool(indexed[int(i)]['success']) for i in ep[flags|trunc]])
    code = replay['event'][:,1:]
    assert np.isin(code,(0,1,2)).all()
    return (np.array([all_scenes[int(i)] for i in replay['episode'][:,0]]),
            dict(target_reached_disagreement=int(np.sum(reached!=flags[flags|trunc])),
                 collision_steps=int((code==1).sum()),offroad_steps=int((code==2).sum()),
                 incident_goal_same_step=int(((code!=0)&flags).sum()),
                 term=int(flags.sum()),trunc=int(trunc.sum()),transitions=flags.size))


def stats(values,ids,seed=SEED):
    values = np.asarray(values,dtype=float)
    ids = np.asarray(ids)
    groups,ix = np.unique(ids,return_inverse=True)
    on = np.isfinite(values)
    mass = np.bincount(ix[on],minlength=len(groups))
    averages = np.bincount(ix[on],weights=values[on],minlength=len(groups))[mass>0]/mass[mass>0]
    k=len(averages)
    if not k:
        return dict(N_scenes=0,mean=None,ci95=[None,None],percentiles={})
    rng = np.random.default_rng(seed)
    boot = np.concatenate([averages[rng.integers(k,size=(200,k))].mean(1) for _ in range(100)])
    return dict(N_scenes=k,mean=float(averages.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),
                percentiles={str(p):float(v) for p,v in zip([5,50,95,99,100],np.percentile(averages,[5,50,95,99,100]))})
