"""Frozen first-action interventions in native C_v9 self-play. No online learning."""
from pathlib import Path
import argparse
import csv
import json
import os
import sys
from time import monotonic

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT.parent/'C_v6'), str(ROOT.parent)]
import common_sp
common_sp.CACHE_DIR = Path(os.environ['TORCHINDUCTOR_CACHE_DIR'])
from common_sp import EVAL_SEED, VAL_MAP_IDS_PATH, atomic_torch_save, enforce_strict_fp32
from C_v9.evaluate import load_agent, cache
import cv6_env
from cv6_model import policy_actions
from C_v7.ranking import fleet, capture, restore
from all_agents_env import rng_copy

cv6_env.BUILD = ROOT/'build/interventions'
STORE = ROOT/'artifacts/interventions'
TABLES = ROOT/'analysis/interventions'
SPEC = json.loads((ROOT/'configs/interventions.json').read_text())
BATCH = SPEC['batch']
assert EVAL_SEED == SPEC['seed']


def load_model(group):
    agent, _ = load_agent(group,300000)
    agent.model.eval().requires_grad_(False)
    return agent


def read(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def tag(obs, distance):
    """Offline, overlapping geometric descriptors in native local frame, never policy inputs."""
    partners = obs[8:225].reshape(31,7)
    x, y, _, length, dx, dy, vel = partners.T
    x, y, vel = 50*x, 50*y, 100*vel
    valid = length>0
    follow = valid & (x>0) & (x<25) & (abs(y)<2) & (dx>np.cos(np.pi/6))
    merge = valid & (abs(x)<15) & (abs(y)>=2) & (abs(y)<8) & (dx>np.cos(np.pi/4))
    merge &= (y*(dy*vel)<0) & (3*abs(dy*vel)>abs(y))
    roads = obs[225:1121].reshape(128,7)
    lane_cross = ((roads[:,6]==0) & (roads[:,2]>0) & (abs(roads[:,5])>np.sin(np.pi/3)) &
                  (np.linalg.norm(roads[:,:2],axis=1)*50<15))
    crossing = valid & (np.hypot(x,y)<20) & (abs(dy)>np.sin(np.pi/3))
    return dict(follow=bool(follow.any()),merge=bool(merge.any()),
                crossing=bool(lane_cross.any() and crossing.any()),
                fast_long=bool(distance>=100 and obs[2]*100>=15), speed0=float(obs[2]*100))


@torch.no_grad()
def snapshots():
    """Replay V8-A once to export native snapshots with exact pre-action anchors."""
    path = STORE/'snapshots.pt'
    if path.exists():
        return
    with np.load(cache('R',300000)/'first_life.npz') as f:
        t, before = f['tick'], f['pre_incident_steps']
        valid = np.flatnonzero(f['clean_before'])
        sample = np.random.default_rng(EVAL_SEED).choice(valid, SPEC['clean_frame_count'], replace=False)
        natural = t==0
        clean = np.isin(np.arange(len(t)),sample)
        enriched = np.isin(before,SPEC['pre_incident_steps'])
        ids = np.flatnonzero(natural|clean|enriched)
        if natural.sum()!=1802:
            raise ValueError('Unexpected first-life count')
        obs_ref, a_ref = f['obs'][ids], f['action'][ids]
        attributes = {k:f[k][ids] for k in ('map_id','agent_slot','track_id','scenario_id','distance','G_c','safe_success')}
        lookup={(int(m),int(s),int(t[ix])):j for j,(ix,m,s) in enumerate(zip(ids,attributes['map_id'],attributes['agent_slot']))}
        if len(lookup)!=len(ids):
            raise ValueError('Duplicate snapshot keys')
    maps = json.loads(VAL_MAP_IDS_PATH.read_text())
    agent, _ = load_agent('R',300000)
    cfg = agent.cfg
    records=[]
    for offset in range(0,len(maps),cfg.drive_envs):
        env = fleet(cfg, maps[offset:offset+cfg.drive_envs])
        try:
            if abs(env.cfg['dt']-.1) > 1e-6:
                raise ValueError("Unexpected simulator dt")
            active = env.active_mask.astype(bool)
            live = active.copy()
            for tick in range(env.max_steps):
                lanes = live.any(1)
                if not lanes.any():
                    break
                obs = env.actor_observations()
                torch.manual_seed(EVAL_SEED+offset*1000+tick)
                acted = active & lanes[:,None]
                actions = np.zeros((*active.shape,2),np.float32)
                actions[acted] = policy_actions(agent,obs[acted],deterministic=True)
                captured = {}
                for i,s in zip(*np.nonzero(live)):
                    j = lookup.get((int(env.maps[i]),int(s),tick))
                    if j is None:
                        continue
                    ix = ids[j]
                    if i not in captured:
                        captured[i]=capture(env,i,actions)
                    row = env.slot_identity(i,s)
                    if (row['track_id']!=attributes['track_id'][j] or row['scenario_id']!=attributes['scenario_id'][j]
                            or not np.array_equal(obs[i,s],obs_ref[j]) or not np.array_equal(actions[i,s],a_ref[j])):
                        raise ValueError(f'Native anchor mismatch {row} t={tick} tick_row={ix} obs_err={np.max(abs(obs[i,s]-obs_ref[j]))} act={actions[i,s]} ref={a_ref[j]} scenario={attributes["scenario_id"][j]} track={attributes["track_id"][j]}')
                    row.update(tick=tick, natural=bool(natural[ix]), clean_frame=bool(clean[ix]),
                               enriched=bool(enriched[ix]), pre_steps=int(before[ix]),
                               distance=float(attributes['distance'][j]), reference_G=float(attributes['G_c'][j]),
                               reference_safe=bool(attributes['safe_success'][j]),
                               **tag(obs[i,s],row['start_goal_distance']))
                    records.append((row,captured[i],obs[i,s].copy()))
                out = env.step_all_agents(actions,lanes)
                live &= ~(out['terminated']|out['truncated'])
        finally:
            env.close()
    if len(records)!=len(ids):
        raise ValueError('Missing snapshots')
    # Group similar remaining horizons to reduce native steps and unused slots.
    records.sort(key=lambda r:(r[0]['tick']//10,r[0]['distance']//20,r[0]['controlled_agents']))
    for j,(row,_,_) in enumerate(records):
        row['snapshot']=j
    with (TABLES/'snapshots.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(records[0][0]))
        w.writeheader()
        w.writerows(row for row,_,_ in records)
    atomic_torch_save(records,path)
    print('snapshots',len(records),dict(natural=int(natural.sum()),clean_frame=int(clean.sum()),enriched=int(enriched.sum())))
    print('geometry', {k:sum(r[0][k] for r in records) for k in ('follow','merge','crossing','fast_long')})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--stage',choices=['snapshots','branch','ranking'],required=True)
    cli.add_argument('--group',choices=list('ABCD'))
    args = cli.parse_args()
    STORE.mkdir(parents=True,exist_ok=True)
    TABLES.mkdir(parents=True,exist_ok=True)
    enforce_strict_fp32(EVAL_SEED,label='C_v9/interventions/'+args.stage)
    start = monotonic()
    if args.stage == 'snapshots':
        snapshots()
    else:
        sys.modules["interventions"]=sys.modules[__name__]
        from C_v9.intervention_probes import branch, rank
        if args.stage=='branch':
            if not args.group:
                cli.error('--group required for branch')
            branch(args.group)
        else:
            rank()
    print(f'{args.stage} done in {monotonic()-start:.2f}s')
