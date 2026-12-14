"""C_v8 first-life fleet evaluation. The history D0 is always opened read-only."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

ROOT = Path(__file__).resolve().parent
V7 = ROOT.parent/'C_v7'
sys.path[:0] = [str(ROOT), str(ROOT.parent/'C_v6'), str(ROOT.parent)]
from C_v6.evaluate import (BASE_FIELDS, FRAME_FIELDS, LEGACY_PLACEHOLDERS,
                           capture_frame, enrich_life, first_life, summarize_lives)

GROUPS = ('D0', 'R', 'E', 'A', 'B', 'C')
MANIFESTS = {'independent': ROOT.parent/'C_v5/configs/independent_validation.json',
             'fresh': V7/'configs/fresh_validation.json'}
FORKS = frozenset(('R','E','A','B'))


def source(group,step):
    return 'D0' if step == 200000 and group in FORKS else group


def checkpoint_path(group, step):
    group = source(group,step)
    path = V7/'D' if group == 'D0' else ROOT/group
    return (path/'checkpoints'/f'step-{step:08d}.pt').resolve()


def load_cv8(checkpoint, group, step):
    import torch
    from cv8_model import create_agent
    from common_sp import EVAL_SEED
    group = source(group,step)
    saved = torch.load(checkpoint, mmap=True, map_location='cpu', weights_only=False)
    expected = ('C_v7','D',step) if group=='D0' else ('C_v8',group,step)
    if (saved['experiment'],saved['group'],saved['gradient_updates']) != expected:
        raise ValueError(f'Unexpected checkpoint {checkpoint} for {expected}')
    agent, cfg, _ = create_agent(saved['native_layout'], group, seed=EVAL_SEED, compile_flag=False)
    agent.load(saved)
    agent.scale.load_state_dict(saved['scale'])
    agent.model.eval()
    return agent, cfg, float(saved['cost_limit'])


def costs(agent,z,a):
    """Two readouts of exactly the same per-member cumulative logits."""
    import torch
    from cv6_model import math
    cfg = agent.cfg
    logits = agent.predictions(z,a,'cost_values')
    bins = torch.linspace(cfg.vmin,cfg.vmax,cfg.num_bins,device=logits.device,dtype=logits.dtype)
    q1 = math.two_hot_inv(logits,cfg)
    q2 = (logits.softmax(-1)*math.symexp(bins)).sum(-1,keepdim=True)
    head = math.two_hot_inv(agent.predictions(z,a,'cost_heads'),cfg)
    return torch.cat([x.mean(0) for x in (head,q1,q2)],dim=-1)


def policy(agent, observations, stochastic, predictions):
    import torch
    from cv8_model import task_scores
    with torch.no_grad():
        obs = torch.as_tensor(observations,dtype=torch.float32,device=agent.device)
        z = agent.model.encode(obs,None)
        sample,info = agent.model.pi(z,None)
        act = (sample if stochastic else info['mean']).clamp(-1,1)
        if not predictions:
            return act.cpu().numpy(),None
        score,p_safe,p = task_scores(agent,z,act)
        pred = torch.cat((score,p_safe,p,costs(agent,z,act)),-1)
        return act.cpu().numpy(),pred.cpu().numpy()


def frame_records(row,trace,pred,dt):
    """Cost labels run all the way to episode end, task labels through the first accident."""
    def field(k):
        return trace[:,FRAME_FIELDS.index(k)]
    event = field('event').astype(np.int8)
    n = len(trace)
    failures = np.flatnonzero(event)
    clean_len = int(failures[0]+1) if failures.size else n
    tick = np.arange(n,dtype=np.int16)
    clean = tick < clean_len
    distance = np.r_[row['start_goal_distance'],field('goal_distance_m')[:-1]]
    k = clean_len-tick
    outcome = 90+int(event[clean_len-1]) if failures.size else 93
    true_class = np.where(clean,k if row['safe_success'] else outcome,0)
    true_score = .99**(n-tick-1) if row['safe_success'] else np.zeros(n)
    gc = np.empty(n)
    tail = 0.
    for i in range(n-1,-1,-1):
        tail = float(event[i]!=0)+.997*tail
        gc[i] = tail
    first_near = np.zeros(n,bool)
    near = np.flatnonzero((distance<=3)&clean)
    if near.size and not row['starts_inside_goal_radius']:
        first_near[near[0]] = True
    data = dict(tick=tick, event=event, G_c=gc, clean_before=clean,
                first_near=first_near, distance=distance, true_class=true_class,
                true_score=true_score, pre_incident_steps=clean_len-tick if failures.size else np.zeros_like(tick),
                speed=field('speed'), progress_mps=(distance-field('goal_distance_m'))/dt,
                action=trace[:,[FRAME_FIELDS.index('action_long'),FRAME_FIELDS.index('action_steer')]],
                cost_head=pred[:,95],cost_q1=pred[:,96],cost_q2=pred[:,97])
    for key in ('map_id','scenario_id','track_id','start_goal_distance','safe_success','is_target'):
        data[key] = np.full(n,row[key])
    task = {key:v[clean] for key,v in data.items() if key not in ('G_c','cost_head','cost_q1','cost_q2')}
    task.update(score=pred[:clean_len,0],p_safe=pred[:clean_len,1],probs=pred[:clean_len,2:95])
    return data,task


def summarize(rows):
    data = summarize_lives(rows)
    entered = sum(r['timeout'] and r['entered_3m'] for r in rows)
    data.update(n_timeout_entered_3m=entered,n_timeout_never_3m=data['n_timeout']-entered)
    for key in ('task_return','process_return','task_reward','process_discounted'):
        data[key] = float(np.mean([r[key] for r in rows]))
    return data


def folder(group,step,cohort='fixed',variant='default_actor',repeat=0):
    group = source(group,step)
    if variant!='default_actor':
        return ROOT/'artifacts'/'T3'/str(step)/variant/str(repeat)
    return (ROOT/group/'evaluations' if cohort=='fixed' else ROOT/cohort/group)/str(step)


def cache(group,step,cohort='fixed'):
    return ROOT/'artifacts'/folder(group,step,cohort).relative_to(ROOT)


def save_frames(path,records):
    path.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        dst = Path(tmp)/path.name
        np.savez(dst,**{k:np.concatenate([r[k] for r in records]) for k in records[0]})
        dst.replace(path)


def run(group,step,cohort='fixed',variant='default_actor',repeat=0):
    import torch
    import common_sp
    from common_sp import EVAL_SEED,VAL_MAP_IDS_PATH,atomic_write_json
    common_sp.CACHE_DIR = Path(os.environ['TORCHINDUCTOR_CACHE_DIR'])
    common_sp.ensure_cache_env()
    import cv6_env
    from C_v4.environment import LOW,HIGH
    group = source(group,step)
    cv6_env.BUILD = ROOT/group/'build/native'
    mixed = variant.startswith('mixed')
    stochastic = variant.endswith('random')
    main = variant=='default_actor'
    if not main and (group!='D0' or cohort!='fixed'):
        raise ValueError('T3 changes only D0 deployment conditions on the fixed maps')

    class Fleet(cv6_env.CV6Env):
        def _new_preferences(self,i,slots,reset=False):
            super()._new_preferences(i,slots,reset)
            if mixed:
                for s in slots:
                    seed = [EVAL_SEED,76220,int(self.maps[i]),int(s),int(self.life_ordinal[i,s])]
                    rng = np.random.default_rng(np.random.SeedSequence(seed))
                    self.conditions[i,s] = (1.,1.,1.) if rng.random()<.10 else rng.uniform(LOW,HIGH)

    path = MANIFESTS.get(cohort,VAL_MAP_IDS_PATH)
    manifest = json.loads(path.read_text())
    maps = manifest if cohort=='fixed' else manifest['map_ids']
    if cohort!='fixed':
        expected = {r['map_id']:(r['scenario_id'],int(r['target_track_id'])) for r in manifest['scenes']}
    checkpoint = checkpoint_path(group,step)
    out = folder(group,step,cohort,variant,repeat)
    out.mkdir(parents=True,exist_ok=True)
    dest = out/'default_actor.json'
    all_csv,targets_csv = out/'default_actor_all_vehicles.csv',out/'default_actor_targets.csv'
    store = cache(group,step,cohort)
    archive,frames = store/'task_predictions.npz',store/'first_life.npz'
    save_obs = main and group=='D0' and cohort=='fixed' and step==275000
    identity = dict(group=group,step=step,cohort=cohort,checkpoint=str(checkpoint),
                    background_checkpoint=str(checkpoint),mode=variant,repeat=repeat,map_ids=maps,
                    evaluation_seed=EVAL_SEED,map_manifest=str(path))
    if dest.exists():
        prior = json.loads(dest.read_text())
        if any(prior[k]!=v for k,v in identity.items()):
            raise ValueError(f'Different evaluation already at {dest}')
        if all_csv.exists() and targets_csv.exists() and (not main or (archive.exists() and frames.exists())):
            return

    precision = common_sp.enforce_strict_fp32(EVAL_SEED,label=f'C_v8/eval/{cohort}/{group}/{step}/{variant}/{repeat}')
    start = monotonic()
    agent,cfg,budget = load_cv8(checkpoint,group,step)
    rows,records,predictions = [],[],[]
    for offset in range(0,len(maps),cfg.drive_envs):
        batch = maps[offset:offset+cfg.drive_envs]
        env = Fleet(cfg.drive_validation_dir,len(batch),EVAL_SEED,cfg.drive_workers,
                    map_ids=batch,evaluation=True,condition_mode='default',route='Global')
        try:
            active = env.active_mask.astype(bool).copy()
            current = active.copy()
            conditions = env.conditions.copy()
            identities = {(i,s):env.slot_identity(i,s) for i,s in zip(*np.nonzero(active))}
            if cohort!='fixed' and any(expected[r['map_id']]!=(r['scenario_id'],int(r['track_id']))
                                       for r in identities.values() if r['is_target']):
                raise ValueError('Target ID differs from held-out manifest')
            dt = float(env.cfg['dt'])
            lens = np.zeros_like(active,dtype=np.int32)
            shape = (env.max_steps,*active.shape)
            cells = np.empty((*shape,len(BASE_FIELDS)),np.float32)
            detail = np.empty((*shape,len(FRAME_FIELDS)),np.float32)
            if main:
                prediction = np.empty((*shape,98),np.float32)
            if save_obs:
                observations = np.empty((env.max_steps,int(active.sum()),1126),np.float32)
            components = {}
            for tick in range(env.max_steps):
                lanes = current.any(axis=1)
                if not lanes.any():
                    break
                # Preserve stochastic noise indices even when other lanes finish early.
                torch.manual_seed(EVAL_SEED+offset*1000+tick+repeat*1000000)
                acted = active if stochastic else active & lanes[:,None]
                actions = np.zeros((*active.shape,2),np.float32)
                packed = env.actor_observations()[acted]
                if save_obs:
                    observations[tick] = env.actor_observations()[active]
                values,pred = policy(agent,packed,stochastic,main)
                actions[acted] = values
                if main:
                    prediction[tick,acted] = pred
                if not np.isfinite(values).all() or (main and not np.isfinite(pred).all()):
                    raise FloatingPointError('Nonfinite action or score')
                o = env.step_all_agents(actions,lanes)
                boundaries = o['terminated'] | o['truncated']
                cells[tick],detail[tick] = capture_frame(o,env,actions,'Global')
                for name,arr in o['reward_terms'].items():
                    if name not in components:
                        components[name] = np.zeros(active.shape,np.float64)
                    components[name][current] += arr[current]
                lens[current] += 1
                current &= ~boundaries
            if current.any():
                raise ValueError('Unclosed first lifecycle')
            for j,((i,s),ident) in enumerate(identities.items()):
                n = lens[i,s]
                row = first_life(ident,conditions[i,s],cells[:n,i,s].astype(np.float64),dt)
                trace = detail[:n,i,s]
                enrich_life(row,trace,'Global',dt)
                row.update({'component_'+key:float(v[i,s]) for key,v in components.items()})
                goal = row['component_goal']
                row.update(task_return=.99**int(n-1) if row['safe_success'] else 0.,
                           process_return=row['ddr_v4_return']-goal, task_reward=goal,
                           process_discounted=row['ddr_v4_discounted']-.95**int(n-1)*goal)
                rows.append(row)
                if main:
                    data,scores = frame_records(row,trace,prediction[:n,i,s].copy(),dt)
                    if save_obs:
                        data['obs'] = observations[:n,j].copy()
                    records.append(data)
                    predictions.append(scores)
        finally:
            env.close()
    targets = [r for r in rows if r['is_target']]
    tout = [r for r in targets if not r['starts_inside_goal_radius']]
    if len(targets)!=256 or len({(r['scenario_id'],r['track_id']) for r in rows})!=len(rows):
        raise ValueError('Missing target or duplicate vehicle identity')
    if cohort=='fixed' and (len(rows),len(tout))!=(1802,224):
        raise ValueError('Incorrect fixed population')
    if cohort=='independent' and len(rows)!=1691 or cohort=='fresh' and len(rows)!=1843:
        raise ValueError('Incorrect re-evaluation vehicle count')
    data = dict(**identity,route='Global',checkpoint_updates=step,precision=precision,
                checkpoint_cost_budget=budget,training_cost_kind='frame',
                reward_discount=float(agent.discount),cost_discount=float(agent.cost_discount),
                policy='actor_sample' if stochastic else 'actor_only',condition_mode='mixed' if mixed else 'default',
                dt=dt,elapsed_seconds=monotonic()-start,all_agents=summarize(rows),
                all_outside=summarize([r for r in rows if not r['starts_inside_goal_radius']]),
                target_all=summarize(targets),target_outside=summarize(tout))
    for row in rows:
        for key in LEGACY_PLACEHOLDERS:
            del row[key]
    with TemporaryDirectory(dir=out) as temp:
        for name,population in ((all_csv,rows),(targets_csv,targets)):
            path = Path(temp)/name.name
            with path.open('w',newline='') as f:
                writer = csv.DictWriter(f,fieldnames=list(population[0]))
                writer.writeheader()
                writer.writerows(population)
            path.replace(name)
        if main:
            save_frames(archive,predictions)
            save_frames(frames,records)
            data.update(task_predictions=str(archive.relative_to(ROOT)),first_life=str(frames.relative_to(ROOT)))
        atomic_write_json(dest,data)
    print(f"{cohort} {group} {step} {variant} #{repeat} safe {data['all_agents']['n_safe_success']}/{len(rows)}, "
          f"target outside {data['target_outside']['n_safe_success']}/{len(tout)}",flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--group',choices=GROUPS,required=True)
    cli.add_argument('--step',type=int,required=True)
    cli.add_argument('--cohort',choices=('fixed',*MANIFESTS),default='fixed')
    args = cli.parse_args()
    run(args.group,args.step,args.cohort)
