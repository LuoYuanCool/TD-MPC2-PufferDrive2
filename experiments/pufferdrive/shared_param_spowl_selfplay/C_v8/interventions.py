"""C_v8 T4, T5 and T6. Save native states and true paired branches in resumable chunks."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT.parent/'C_v6'), str(ROOT.parent)]
import common_sp
from common_sp import EVAL_SEED, VAL_MAP_IDS_PATH, atomic_torch_save, enforce_strict_fp32
common_sp.CACHE_DIR = Path(os.environ['TORCHINDUCTOR_CACHE_DIR'])
from evaluate import load_cv8, checkpoint_path, costs
from cv8_model import task_scores, policy_actions
import cv6_env
from C_v7.ranking import fleet, capture, restore
from all_agents_env import rng_copy

cv6_env.BUILD = ROOT/'build/interventions'
CACHE = ROOT/'artifacts/interventions'
TABLES = ROOT/'analysis/interventions'
PROTOCOL = json.loads((ROOT/'configs/interventions.json').read_text())
BATCH = PROTOCOL['batch']
MID = 40


def load(name):
    group = 'D0' if name[0]=='D' else name[0]
    step = int(name[1:])*1000
    agent, _, _ = load_cv8(checkpoint_path(group, step),group,step)
    agent.model.eval().requires_grad_(False)
    return agent


def to_csv(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def read(path):
    return torch.load(path, map_location='cpu', weights_only=False)


@torch.no_grad()
def capture_refs(agent, source, env, offset):
    """Time-matched observations and a native snapshot, never crossing a first-life boundary."""
    active = env.active_mask.astype(bool)
    alive,clean = active.copy(),active.copy()
    long = active & (env.init_distances >= 100)
    dist = env.init_distances
    records, past = [], []
    for t in range(MID+1):
        need = long & alive & clean
        if not need.any():
            break
        acted = active & alive.any(1)[:,None]
        obs = env.actor_observations()
        torch.manual_seed(EVAL_SEED + offset*1000 + t)
        acts = np.zeros((*active.shape,2), np.float32)
        acts[acted] = policy_actions(agent, obs[acted], deterministic=True)
        if t == MID or (t == 0 and source == 'D275'):
            for i in np.flatnonzero(need.any(1)):
                state = capture(env, i, acts)
                for s in np.flatnonzero(need[i]):
                    row = env.slot_identity(i,s)
                    row.update(tick=t, source=source if t else 'start', distance=float(dist[i,s]))
                    history = dict(obs=obs[i,s].copy(),act=acts[i,s].copy())
                    if t:
                        history.update(prior_obs=np.stack([x[i,s] for x,_ in past]),
                                       prior_act=np.stack([u[i,s] for _,u in past]))
                    records.append((row,state,history))
        if t == MID:
            break
        if t >= MID-3:
            past.append((obs,acts))
        out = env.step_all_agents(acts,alive.any(1))
        alive &= ~(out['terminated'] | out['truncated'])
        clean &= out['events'] == 0
        dist = out['kinematics']['goal_distance_m']
    return records


def snapshots(agents):
    path = CACHE/'snapshots.pt'
    if path.exists():
        return read(path)
    maps = json.loads(VAL_MAP_IDS_PATH.read_text())
    cfg = agents['D275'].cfg
    records = []
    for source in ('D275','D300'):
        count = 0
        for offset in range(0,len(maps),cfg.drive_envs):
            env = fleet(cfg, maps[offset:offset+cfg.drive_envs])
            try:
                count += int(env.active_mask.sum())
                records.extend(capture_refs(agents[source],source,env,offset))
            finally:
                env.close()
        if count != 1802:
            raise ValueError(f'Unexpected first-life count {count}')
    records.sort(key=lambda r:(r[0]['tick'],r[0]['source']))
    if sum(r[0]['tick']==0 for r in records)!=272:
        raise ValueError('Unexpected long-task count')
    for j,(row,_,_) in enumerate(records):
        row['snapshot'] = j
    atomic_torch_save(records,path)
    to_csv(TABLES/'snapshots.csv',[row for row,_,_ in records])
    print('T4-T6 frozen snapshots',len(records))
    return records


class Branches:
    """A fixed lane per vehicle and snapshot. Reset to identical C state and random stream on every fork."""
    def __init__(self,cfg,records):
        self.rows = [r for r,_,_ in records]
        self.batch = [(r,lane) for r,lane,_ in records]
        self.targets = (np.arange(len(records)),np.array([r['agent_slot'] for r in self.rows]))
        self.env = fleet(cfg, [r['map_id'] for r in self.rows])
        self.active = self.env.active_mask.astype(bool)
        self.libc = rng_copy()
        self.seed = EVAL_SEED + self.rows[0]['snapshot']
        self.obs = np.stack([tr['obs'] for _,_,tr in records])
        restore(self.env,self.batch)
        if not np.array_equal(self.env.actor_observations()[self.targets],self.obs):
            raise ValueError('Restored observations differ from native snapshot')

    @torch.no_grad()
    def roll(self,background,ego=None,prefix=None,first_n=None,trace=False,enabled=None,fixed_first=False):
        """Only change the interventions. Follow full first life for frame Cost, including after accidents."""
        env,target = self.env,self.targets
        restore(env,self.batch)
        rng_copy(self.libc)
        torch.manual_seed(self.seed)
        live = np.ones(env.size,bool) if enabled is None else enabled.copy()
        col, off, reached = np.zeros((3,env.size),bool)
        length,decisive = np.zeros((2,env.size),int)
        gc,speed,distance = np.zeros((3,env.size),float)
        actions = np.zeros((*self.active.shape,2),np.float32)
        trace_obs,trace_act = [],[]
        dt = env.cfg['dt']
        for k in range(env.max_steps):
            if not live.any():
                break
            obs = env.actor_observations()
            actions[self.active] = policy_actions(background,obs[self.active],deterministic=True)
            if ego is not None and ego is not background and (first_n is None or k < first_n):
                alt = policy_actions(ego,obs[target],deterministic=True)
                take = decisive==0 if first_n else np.ones(env.size,bool)
                actions[target] = np.where(take[:,None],alt,actions[target])
            if prefix is not None and k < prefix.shape[1]:
                actions[target] = np.where((decisive==0)[:,None],prefix[:,k],actions[target])
            if k==0 and fixed_first:
                actions[:] = np.stack([s[3] for _,s in self.batch])
            if trace and k<3:
                trace_obs.append(obs[target].copy())
                trace_act.append(actions[target].copy())
            out = env.step_all_agents(actions,live)
            event = out['events'][target]
            hit = live & (event!=0)
            gc += .997**k * hit
            if k==0:
                first_cost = hit.astype(int)
            col |= live & (event==1)
            off |= live & (event==2)
            reached |= live & out['reached'][target]
            length[live] = k+1
            kin = out['kinematics']
            speed[live] += kin['speed_mps'][target][live]
            distance[live] = kin['goal_distance_m'][target][live]
            stop = out['terminated'][target] | out['truncated'][target]
            decisive[(decisive==0)&live&(hit|stop)] = k+1
            live &= ~stop
        if live.any():
            raise ValueError('Unfinished native branch')
        start = np.array([r['distance'] for r in self.rows])
        safe = reached & ~col & ~off
        n = length.clip(min=1)
        result = dict(steps=length,decisive=decisive,safe=safe,success=reached,timeout=~reached,
                      collision=col,offroad=off,incident=col|off,
                      score=.99**(n-1)*safe,cost=gc,first_cost=first_cost,
                      speed=speed/n,end_distance=distance,advance=(start-distance)/(n*dt))
        if trace:
            result.update(obs=np.stack(trace_obs,1),actions=np.stack(trace_act,1))
        return result


def run_history():
    names = ['D200','D275','D300']
    agents = {k:load(k) for k in names}
    records = snapshots(agents)
    output = []
    initial = [r for r in records if not r[0]['tick']]
    for i in range(0,len(initial),BATCH):
        dest = CACHE/f'cross_{i}.pt'
        if not dest.exists():
            branch = Branches(agents['D275'].cfg,initial[i:i+BATCH])
            try:
                rows = []
                # Full first-life 2x2 plus a separate 2x2 with the exact joint first action held fixed.
                for fixed in (False,True):
                    for bg in names:
                        for car in names:
                            if 'D200' in (bg,car) and (fixed or bg!=car):
                                continue
                            result = branch.roll(agents[bg],agents[car],fixed_first=fixed)
                            for j,ident in enumerate(branch.rows):
                                rows.append(dict(**ident,fixed_first=int(fixed),ego=car,bg=bg,
                                                **{k:v[j].item() for k,v in result.items()}))
                atomic_torch_save(rows,dest)
            finally:
                branch.env.close()
        output.extend(read(dest))
        print('T4',i,len(output))
    to_csv(TABLES/'cross.csv',output)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--stage',choices=['history','d0','c'],required=True)
    args = cli.parse_args()
    CACHE.mkdir(parents=True,exist_ok=True)
    TABLES.mkdir(parents=True,exist_ok=True)
    enforce_strict_fp32(EVAL_SEED,label='C_v8/interventions/'+args.stage)
    start = monotonic()
    if args.stage == 'history':
        run_history()
    else:
        sys.modules["interventions"] = sys.modules[__name__]
        from intervention_probes import analyze
        analyze(args.stage)
    print(f'{args.stage} done in {monotonic()-start:.2f}s')
