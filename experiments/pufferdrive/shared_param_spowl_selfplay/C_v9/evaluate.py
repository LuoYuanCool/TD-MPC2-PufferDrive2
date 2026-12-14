"""C_v9. Native deterministic self-play with C_v8's three scenario lists and first-life protocol."""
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
V8 = ROOT.parent / 'C_v8'
sys.path[:0] = [str(ROOT), str(ROOT.parent / 'C_v6'), str(ROOT.parent)]
from C_v6.evaluate import (BASE_FIELDS, FRAME_FIELDS, LEGACY_PLACEHOLDERS,
                           capture_frame, enrich_life, first_life, summarize_lives)

MANIFESTS = {'independent': ROOT.parent / 'C_v5/configs/independent_validation.json',
             'fresh': ROOT.parent / 'C_v7/configs/fresh_validation.json'}
N_CARS = {'fixed': 1802, 'independent': 1691, 'fresh': 1843}
STEPS = tuple(range(200000, 300001, 25000))
GAMMA = .997


def checkpoint_path(group, step):
    if group == 'R':
        src = ROOT.parent/'C_v7/D' if step == 200000 else V8/'A'
    else:
        src = ROOT/group
    return (src/'checkpoints'/f'step-{step:08d}.pt').resolve()


def load_agent(group, step):
    import torch
    from common_sp import EVAL_SEED
    if group == 'R':
        from C_v8.cv8_model import create_agent
        name, version, key = ('D0','C_v7','D') if step == 200000 else ('A','C_v8','A')
        # C_v8.cv8_model prepends its own experiment to sys.path.
        sys.path.insert(0, str(ROOT))
    else:
        from cv9_model import create_agent
        name, version, key = group, 'C_v9', group
    checkpoint = checkpoint_path(group, step)
    saved = torch.load(checkpoint, mmap=True, map_location='cpu', weights_only=False)
    if (saved['experiment'], saved['group'], saved['gradient_updates']) != (version, key, step):
        raise ValueError(f'Unexpected checkpoint {checkpoint} for {group}@{step}')
    agent, cfg, _ = create_agent(saved['native_layout'], name, seed=EVAL_SEED, compile_flag=False)
    agent.load(saved)
    agent.scale.load_state_dict(saved['scale'])
    agent.model.eval()
    return agent, cfg


def folder(group, step, cohort='fixed', root=ROOT):
    return (root/group/'evaluations' if cohort=='fixed' else root/cohort/group)/str(step)


def cache(group, step, cohort='fixed'):
    return folder(group,step,cohort,ROOT/'artifacts')


def frame_data(row, trace, obs, dt):
    """Pre-action inputs and post-action labels, including the incident and final action."""
    def field(name):
        return trace[:, FRAME_FIELDS.index(name)]

    tick = np.arange(len(trace), dtype=np.int16)
    event = field('event').astype(np.int8)
    cost = (event != 0).astype(np.float32)
    incidents = np.flatnonzero(cost)
    first = int(incidents[0]) if incidents.size else -1
    clean = (tick <= first) if incidents.size else np.ones(len(trace),bool)
    distance = np.r_[row['start_goal_distance'], field('goal_distance_m')[:-1]]
    g = np.empty(len(trace), np.float64)
    tail = 0.
    for i in range(len(trace)-1, -1, -1):
        tail = float(cost[i]) + GAMMA*tail
        g[i] = tail
    reached, limit = field('reached').astype(bool), field('time_limit').astype(bool)
    done = reached | limit
    if not done[-1] or done[:-1].any() or int(cost.sum()) != row['episode_cost']:
        raise ValueError('Inconsistent first-life boundary or incident counter')
    row.update(incident=bool(incidents.size), first_incident_tick=first, g0=float(g[0]),
               post_frames=max(0, len(incidents)-1),
               post_cost=float(g[first+1]) if 0<=first<len(trace)-1 else 0.,
               repeat_events=max(0,row['collision_events']+row['offroad_events']-1))
    if obs is None:
        return
    data = dict(obs=obs, tick=tick, event=event, cost=cost, G_c=g, clean_before=clean,
                pre_incident_steps=first+1-tick if incidents.size else np.zeros_like(tick),
                reached=reached, true_time_limit=limit, done=done,
                distance=distance, speed=field('speed'),
                progress_mps=(distance-field('goal_distance_m'))/dt,
                action=trace[:, [FRAME_FIELDS.index('action_long'), FRAME_FIELDS.index('action_steer')]])
    for key in ('map_id','scenario_id','track_id','agent_slot','start_goal_distance','safe_success','is_target'):
        data[key] = np.full(len(trace), row[key])
    return data


def summarize(rows):
    d = summarize_lives(rows)
    for key in ('task_return','process_return','task_reward','process_discounted','g0','post_cost','post_frames','repeat_events'):
        d[key] = float(np.mean([r[key] for r in rows]))
    d.update(n_incident=sum(r['incident'] for r in rows),incident_rate=np.mean([r['incident'] for r in rows]).item())
    return d


def _rollout(agent, cfg, maps, expected, save_obs):
    import torch
    from common_sp import EVAL_SEED
    from cv6_model import policy_actions
    from C_v7.ranking import fleet
    rows, records = [], []
    for offset in range(0, len(maps), cfg.drive_envs):
        env = fleet(cfg, maps[offset:offset+cfg.drive_envs])
        try:
            active = env.active_mask.astype(bool).copy()
            current, conditions = active.copy(), env.conditions.copy()
            identities = {(i,s):env.slot_identity(i,s) for i,s in zip(*np.nonzero(active))}
            if expected and any(expected[r['map_id']] != (r['scenario_id'],int(r['track_id']))
                                for r in identities.values() if r['is_target']):
                raise ValueError('Target ID differs from held-out manifest')
            dt = float(env.cfg['dt'])
            lens = np.zeros_like(active,dtype=np.int32)
            shape = (env.max_steps,*active.shape)
            cells = np.empty((*shape,len(BASE_FIELDS)),np.float32)
            detail = np.empty((*shape,len(FRAME_FIELDS)),np.float32)
            if save_obs:
                observations = np.empty((env.max_steps,int(active.sum()),1126),np.float32)
            components = {}
            for tick in range(env.max_steps):
                lanes = current.any(axis=1)
                if not lanes.any():
                    break
                torch.manual_seed(EVAL_SEED + offset*1000 + tick)
                # Same deterministic policy for respawned partners while the lane is in use.
                acted = active & lanes[:,None]
                actions = np.zeros((*active.shape,2),np.float32)
                packed = env.actor_observations()
                if save_obs:
                    observations[tick] = packed[active]
                actions[acted] = policy_actions(agent,packed[acted],deterministic=True)
                if not np.isfinite(actions).all():
                    raise FloatingPointError('Nonfinite actor action')
                o = env.step_all_agents(actions,lanes)
                cells[tick], detail[tick] = capture_frame(o,env,actions,'Global')
                for name,arr in o['reward_terms'].items():
                    if name not in components:
                        components[name] = np.zeros(active.shape,np.float64)
                    components[name][current] += arr[current]
                lens[current] += 1
                current &= ~(o['terminated'] | o['truncated'])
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
                record = frame_data(row,trace,observations[:n,j].copy() if save_obs else None,dt)
                if save_obs:
                    records.append(record)
        finally:
            env.close()
    return dt, rows, records


def _history(cohort, step):
    return folder('D0' if step==200000 else 'A', step, cohort, V8)


def _alias(source, dst):
    """Link only shared read-only observation arrays inside this experiment."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if source != dst and not dst.exists():
        dst.symlink_to(os.path.relpath(source,dst.parent))


def _check_common_actor(group):
    import torch
    common = torch.load(checkpoint_path('R',200000),mmap=True,map_location='cpu',weights_only=False)['model']
    branch = torch.load(checkpoint_path(group,200000),mmap=True,map_location='cpu',weights_only=False)
    if (branch['group'],branch['gradient_updates']) != (group,200000):
        raise ValueError('Incorrect 200K checkpoint')
    keys = [k for k in common if k.startswith(('_encoder.', '_pi.'))]
    if not keys or any(not torch.equal(branch['model'][k],common[k]) for k in keys):
        raise ValueError(f'{group} does not share the 200K driving policy')


def run(group,step,cohort='fixed'):
    import common_sp
    from common_sp import EVAL_SEED,VAL_MAP_IDS_PATH,atomic_write_json
    common_sp.CACHE_DIR = Path(os.environ['TORCHINDUCTOR_CACHE_DIR'])
    common_sp.ensure_cache_env()
    import cv6_env
    cv6_env.BUILD = ROOT/'build/evaluation'
    path = MANIFESTS.get(cohort,VAL_MAP_IDS_PATH)
    manifest = json.loads(path.read_text())
    maps = manifest if cohort=='fixed' else manifest['map_ids']
    expected = None
    if cohort!='fixed':
        expected = {r['map_id']:(r['scenario_id'],int(r['target_track_id'])) for r in manifest['scenes']}
    checkpoint = checkpoint_path(group,step)
    out = folder(group,step,cohort)
    out.mkdir(parents=True,exist_ok=True)
    dest = out/'default_actor.json'
    all_csv,targets_csv = out/'default_actor_all_vehicles.csv',out/'default_actor_targets.csv'
    frames = cache(group,step,cohort)/'first_life.npz'
    save_obs = cohort=='fixed' and step in (200000,300000)
    identity = dict(group=group,step=step,cohort=cohort,checkpoint=str(checkpoint),
                    background_checkpoint=str(checkpoint),mode='default_actor',map_ids=maps,
                    evaluation_seed=EVAL_SEED,map_manifest=str(path))
    if dest.exists():
        prior = json.loads(dest.read_text())
        if any(prior[k]!=v for k,v in identity.items()):
            raise ValueError(f'Different evaluation already at {dest}')
        if all_csv.exists() and targets_csv.exists() and (not save_obs or frames.exists()):
            return

    # R and the common 200K start: reuse held-out history and add full fixed inputs only once.
    if step==200000:
        _check_common_actor(group)
        if cohort=='fixed':
            for branch in 'ABCD':
                src = folder(branch,step,cohort)
                if src==out or not (src/'default_actor.json').exists():
                    continue
                record = json.loads((src/'default_actor.json').read_text())
                if not (ROOT/record['first_life']).exists():
                    continue
                _alias(ROOT/record['first_life'],frames)
                for name in (all_csv,targets_csv):
                    _alias(src/name.name,name)
                record.update(identity,first_life=str(frames.relative_to(ROOT)),shared_actor=branch)
                atomic_write_json(dest,record)
                return
    if cohort!='fixed' and (group=='R' or step==200000):
        return
    precision = common_sp.enforce_strict_fp32(EVAL_SEED,label=f'C_v9/eval/{cohort}/{group}/{step}')
    start = monotonic()
    agent,cfg = load_agent(group,step)
    dt,rows,records = _rollout(agent,cfg,maps,expected,save_obs)
    targets = [r for r in rows if r['is_target']]
    tout = [r for r in targets if not r['starts_inside_goal_radius']]
    if (len(targets)!=256 or len({(r['scenario_id'],r['track_id']) for r in rows})!=len(rows)
        or len(rows)!=N_CARS[cohort] or (cohort=='fixed' and len(tout)!=224)):
        raise ValueError('Missing target or incorrect first-life population')
    data = dict(**identity,route='Global',checkpoint_updates=step,precision=precision,
                training_cost_kind='frame',reward_discount=float(agent.discount),cost_discount=float(agent.cost_discount),
                policy='actor_only',condition_mode='default',dt=dt,elapsed_seconds=monotonic()-start,
                all_agents=summarize(rows),all_outside=summarize([r for r in rows if not r['starts_inside_goal_radius']]),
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
    if save_obs:
        from C_v8.evaluate import save_frames
        save_frames(frames,records)
        data['first_life'] = str(frames.relative_to(ROOT))
        if group=='R' or step==200000:
            hist = _history(cohort,step)
            m = json.loads((hist/'default_actor.json').read_text())
            with np.load(V8/m['first_life']) as a, np.load(frames) as b:
                data['historical_frames_match'] = all(np.array_equal(a[k], b[k]) for k in
                    ('scenario_id','track_id','tick','event'))
                if data['historical_frames_match']:
                    data['max_action_difference'] = float(np.abs(a['action']-b['action']).max())
    atomic_write_json(dest,data)
    print(f"{cohort} {group} {step} safe {data['all_agents']['n_safe_success']}/{len(rows)}, "
          f"outside {data['target_outside']['n_safe_success']}/{len(tout)}",flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--group',choices=tuple('RABCD'),required=True)
    cli.add_argument('--step',type=int,choices=STEPS,required=True)
    cli.add_argument('--cohort',choices=('all',*N_CARS),default='all')
    args = cli.parse_args()
    if args.group=='R' and args.step!=300000:
        cli.error('V8-A requires only the 300K fixed observation replay')
    for cohort in N_CARS if args.cohort=='all' else [args.cohort]:
        run(args.group,args.step,cohort)
