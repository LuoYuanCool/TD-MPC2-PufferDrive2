"""C_v6 first-life closed loops. One invocation per route, cohort, mode and step."""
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
SELFPLAY = ROOT.parent
sys.path.insert(0, str(SELFPLAY))
from C_v4.evaluate import BASE_FIELDS, MODES as NATIVE_MODES, first_life, summarize
from C_v5.evaluate import RecurrentFleet

MODES = {k:v for k,v in NATIVE_MODES.items() if k != 'heterogeneous_actor'}
MODES['all_ppo'] = ('default', 'all_ppo')
RESCORES = {'DDR-v3':'ddr_v3', 'Global':'ddr_v4_global', 'Deadline':'ddr_v4_deadline'}
FRAME_FIELDS = ('speed', 'speed_legacy', 'accel', 'action_long', 'action_steer',
                'v_free', 'v_curve', 'v_lead', 'v_ref', 'p_max', 'raw_progress', 'progress',
                'ddr_v3', 'ddr_v4_global', 'ddr_v4_deadline', 'speed_reward', 'native_reward',
                'event', 'reached', 'time_limit', 'goal_distance_m', 'ttc_risk', 'comfort_cost')
LEGACY_PLACEHOLDERS = ('ddr_v1_return', 'ddr_v2_return')


def load_policy(checkpoint, route, step, planner):
    import torch
    from cv6_model import create_agent, cv4
    from common_sp import EVAL_SEED
    saved = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=False)
    if saved['gradient_updates'] != step:
        raise ValueError(f'Checkpoint {checkpoint} is not at step {step}')
    if route == 'C_v4':
        if saved['experiment'] != 'C_v4':
            raise ValueError('Wrong historical baseline')
        constructor = cv4.create_agent
    else:
        if saved['experiment'] != 'C_v6' or saved['route'] != route:
            raise ValueError(f'Checkpoint {checkpoint} does not belong to {route}')
        constructor = create_agent
    compiled = planner in ('reward_mppi', 'full_spowl')
    agent, cfg, _ = constructor(saved['native_layout'], seed=EVAL_SEED, compile_flag=compiled)
    agent.load(saved)
    agent.scale.load_state_dict(saved['scale'])
    if not (np.isclose(float(agent.discount), .95) and np.isclose(float(agent.cost_discount), .997)):
        raise ValueError('Wrong discount for closed-loop evaluation')
    budget = float(saved['cost_limit'])
    if planner == 'full_spowl':
        if not np.isfinite(budget) or budget < 0:
            raise ValueError('Invalid safety budget')
        agent.model.cost_limit.fill_(budget)
        agent.safe['cost_limit'] = budget
    agent.model.eval()
    return agent, cfg, budget


def capture_frame(o, env, actions, route):
    """All three reward scores refer to this exact physical transition, before respawn."""
    k, ix, comp = o['kinematics'], env.ix, env.components
    scores = o['rescore']
    legacy = route == 'C_v4'
    active = o['step_mask']
    if not legacy and not np.allclose(o['rewards_ddr'][active], scores[route][active], atol=1e-6, rtol=1e-6):
        raise ValueError('Applied DDR-v4 differs from native parallel rescore')
    if legacy:
        # Native curve/lead limits are capped by the local free speed. Clipping
        # both to 10 reconstructs the old limits from the 30 m/s Global trace.
        v_free = np.full_like(k['v_free'], 10.)
        v_curve, v_lead = np.minimum(k['v_curve'], 10.), np.minimum(k['v_lead'], 10.)
        v_ref = np.minimum(v_curve, v_lead)
        p_max, progress = np.ones_like(v_free), np.clip(k['raw_progress'], -1., 1.)
        speed_reward = o['rescore_terms']['DDR-v3']['speed']
    else:
        v_free, v_curve, v_lead, v_ref = (k[key] for key in ('v_free','v_curve','v_lead','v_ref'))
        p_max, progress = k['p_max'], k['progress']
        speed_reward = o['reward_terms']['speed']
    # first_life/summarize predate C_v6. Ignore obsolete v1/v2 slots and drop
    # their keys before serialization, so no v4 quantity is reported as v1/v2.
    filler = np.zeros_like(v_free)
    native = np.stack([k['goal_distance_m'], k['distance_m'], k['speed_mps'], o['events'],
        o['reached'], o['terminated'], o['truncated'], filler, filler,
        scores['DDR-v3'], o['native_reward'], k['lead_gap_m'], comp[...,ix['comfort_cost']],
        comp[...,ix['risk_cost']], comp[...,ix['threat']], abs(comp[...,ix['longitudinal_jerk']]),
        abs(comp[...,ix['steering_change']]), comp[...,ix['ttc_capped_s']], o['time_limit']], axis=-1)
    frames = np.stack([k['speed_mps'], env.stats_all['speed'], k['accel_mps2'],
                       actions[...,0], actions[...,1], v_free, v_curve, v_lead, v_ref, p_max,
                       k['raw_progress'], progress, scores['DDR-v3'], scores['Global'], scores['Deadline'],
                       speed_reward, o['native_reward'], o['events'], o['reached'], o['time_limit'],
                       k['goal_distance_m'], k['risk_cost'], k['comfort_cost']], axis=-1)
    if not np.isfinite(frames[active]).all():
        raise FloatingPointError('Nonfinite diagnostic frame')
    return native, frames


def enrich_life(row, frames, route, dt):
    col = lambda key: frames[:,FRAME_FIELDS.index(key)].astype(np.float64)
    t = np.arange(len(frames))
    early = t < round(1/dt)
    row.update(average_speed_legacy=float(col('speed_legacy').mean()),
               accel_first_1s_mps2=float(col('accel')[early].mean()),
               action_long_first_1s=float(col('action_long')[early].mean()),
               speed_first_3s_mps=float(col('speed')[t < round(3/dt)].mean()),
               speed_change_first_1s_mps=float(col('speed')[early][-1] - row['v0']),
               longitudinal_saturation_frames=int((abs(col('action_long')) > .95).sum()),
               speed_reward_sum=float(col('speed_reward').sum()))
    for k in (10, 15, 20, 25):
        row[f'speed_gt_{k}_frames'] = int((col('speed') > k).sum())
    for name in RESCORES.values():
        value = col(name)
        row[name+'_return'] = float(value.sum())
        row[name+'_discounted'] = float(np.dot(.95 ** t, value))
    for suffix in ('_return', '_discounted'):
        row['ddr_v4'+suffix] = row[RESCORES[route]+suffix] if route != 'C_v4' else None


def summarize_lives(rows):
    data = summarize(rows)
    for key in LEGACY_PLACEHOLDERS:
        del data[key]
    for event in ('collision', 'offroad'):
        n = data[event+'_events']
        data[event+'_mean_duration_frames'] = data[event+'_frames']/n if n else None
    for key in ('average_speed_legacy', 'v0', 'accel_first_1s_mps2', 'speed_first_3s_mps',
                'action_long_first_1s', 'speed_change_first_1s_mps', 'speed_reward_sum',
                *(k + suffix for k in (*RESCORES.values(), 'ddr_v4') for suffix in ('_return', '_discounted'))):
        data[key] = float(np.mean([r[key] for r in rows])) if rows[0][key] is not None else None
    for key in ('longitudinal_saturation', *(f'speed_gt_{s}' for s in (10,15,20,25))):
        data[key+'_rate'] = sum(r[key+'_frames'] for r in rows) / data['frames']
    return data


def planning_summary(calls, decisions, outside):
    from spowl_agent import TELEMETRY
    if not calls:
        return {}
    relevant = [(sec,nout if outside else n) for sec,n,nout in calls if (nout if outside else n) > 0]
    if not relevant:
        return {}
    seconds = sum(t for t,_ in relevant)
    count = sum(n for _,n in relevant)
    steady = [(t,nout if outside else n) for t,n,nout in calls[1:] if (nout if outside else n) > 0]
    obj = dict(batched_calls=len(relevant), choices=count, elapsed_seconds=seconds,
               mean_batch_ms=1000*seconds/len(relevant),
               mean_batch_ms_excluding_first=1000*sum(t for t,_ in steady)/len(steady) if steady else None)
    if decisions:
        arr = np.concatenate(decisions)
        if len(arr) != count:
            raise ValueError('Planner telemetry does not cover first-life actions')
        for i,k in enumerate(TELEMETRY):
            obj[k] = float(np.nanmean(arr[:,i])) if np.isfinite(arr[:,i]).any() else None
            if k in ('plan_accepted','plan_rejected','policy_fallback','numeric_failure'):
                obj[k+'_count'] = int(arr[:,i].sum())
    return obj


def run(route, checkpoint, step, mode, output, map_manifest=None):
    import torch
    import common_sp
    if 'C_v6' in os.getenv('TMPDIR', ''):
        common_sp.CACHE_DIR = Path(os.environ['TMPDIR'])
    common_sp.ensure_cache_env()
    from common_sp import EVAL_SEED, VAL_MAP_IDS_PATH, atomic_write_json, enforce_strict_fp32
    from cv6_model import policy_actions
    from cv6_env import CV6Env
    from mixed_env import frozen_policy, PPO_CHECKPOINT, PPO_RECORD

    if not output.is_relative_to(ROOT):
        raise ValueError('Evaluation artifacts must stay in C_v6')
    if (mode != 'default_actor' and step != 200000) or (mode == 'all_ppo' and route != 'C_v4'):
        raise ValueError('Only the requested 200K protocol supports this mode')
    out = output / str(step)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / (mode + '.json')
    all_csv = out / (mode+'_all_vehicles.csv')
    targets_csv = out / (mode+'_targets.csv')
    archive = out / (mode+'_frames.npz')
    if map_manifest:
        manifest = json.loads(map_manifest.read_text())
        if not manifest['available']:
            raise ValueError('Independent dataset unavailable')
        maps = manifest['map_ids']
        expected = {r['map_id']:(r['scenario_id'],int(r['target_track_id'])) for r in manifest['scenes']}
    else:
        maps = json.loads(VAL_MAP_IDS_PATH.read_text())
        expected = None
    if len(maps) != 256 or len(set(maps)) != 256:
        raise ValueError('Expected 256 distinct evaluation scenes')
    if dest.exists():
        previous = json.loads(dest.read_text())
        identity = dict(route=route, checkpoint=str(checkpoint), checkpoint_updates=step, mode=mode,
                        map_ids=maps, map_manifest=str(map_manifest or VAL_MAP_IDS_PATH), evaluation_seed=EVAL_SEED)
        if any(previous.get(k) != v for k,v in identity.items()):
            raise ValueError(f'Another evaluation already owns {dest}')
        if all(p.exists() for p in (all_csv, targets_csv, archive)):
            return
    cm, planner = MODES[mode]
    precision = enforce_strict_fp32(EVAL_SEED, label=f'C_v6/eval/{route}/{step}/{mode}')
    start = monotonic()
    agent, cfg, budget = load_policy(checkpoint, route, step, planner)
    ppo = None
    rows, traces = [], []
    calls, decisions, outside_decisions = [], [], []
    for offset in range(0, len(maps), cfg.drive_envs):
        group = maps[offset:offset+cfg.drive_envs]
        env = CV6Env(cfg.drive_validation_dir, len(group), EVAL_SEED, cfg.drive_workers,
                     map_ids=group, evaluation=True, condition_mode=cm,
                     route=route if route != 'C_v4' else 'Global')
        try:
            if env.width != 1121 or env.actor_observations().shape[-1] != 1126:
                raise ValueError('Unexpected native/task-conditioned input shape')
            recurrent = None
            if planner == 'all_ppo':
                if ppo is None:
                    ppo = frozen_policy(env.envs[0])
                recurrent = RecurrentFleet(ppo, env)
            active = env.active_mask.astype(bool).copy()
            current = active.copy()
            condition = env.conditions.copy()
            identities = {(i,s):env.slot_identity(i,s) for i,s in zip(*np.nonzero(active))}
            if expected and any(expected[r['map_id']] != (r['scenario_id'],int(r['track_id']))
                                for r in identities.values() if r['is_target']):
                raise ValueError('Unexpected target identity in independent manifest')
            dt = float(env.cfg['dt'])
            lens = np.zeros_like(active, dtype=np.int32)
            cells = np.empty((env.max_steps, *active.shape, len(BASE_FIELDS)), dtype=np.float32)
            detail = np.empty((env.max_steps, *active.shape, len(FRAME_FIELDS)), dtype=np.float32)
            components = {}
            first = np.ones(env.size, dtype=bool)
            lane = np.arange(env.size)
            target = np.zeros_like(active)
            target[lane, env.targets] = True
            outside_target = env.init_distances[lane, env.targets] >= 2.
            agent.plan_mean.zero_()
            for tick in range(env.max_steps):
                lanes = current.any(axis=1)
                if not lanes.any():
                    break
                torch.manual_seed(EVAL_SEED + offset * 1000 + tick)
                acted = active & lanes[:,None]
                packed = env.actor_observations()
                if route == 'C_v4':
                    packed = packed[...,:1124]
                actions = np.zeros((*active.shape, 2), np.float32)
                actor_mask = acted.copy()
                if planner in ('full_spowl', 'reward_mppi'):
                    actor_mask &= ~target
                    tracked = current[lane, env.targets]
                    tracked_out = tracked & outside_target
                    t0 = monotonic()
                    acts, mean, stats, bad, _ = agent.step_actions(packed[lane,env.targets],first,
                                                                   mode=planner,evaluation=True)
                    calls.append((monotonic()-t0, int(tracked.sum()), int(tracked_out.sum())))
                    if bad[lanes].any():
                        raise FloatingPointError('Nonfinite target planner action')
                    agent.plan_mean.copy_(mean)
                    actions[lane,env.targets] = acts
                    if planner == 'full_spowl':
                        if tracked.any():
                            decisions.append(stats[tracked])
                        if tracked_out.any():
                            outside_decisions.append(stats[tracked_out])
                elif recurrent is not None:
                    actor_mask.fill(False)
                    actions[acted] = recurrent.actions(env.obs_all, acted)
                if actor_mask.any():
                    actions[actor_mask] = policy_actions(agent, packed[actor_mask], deterministic=True)
                if not np.isfinite(actions[acted]).all():
                    raise FloatingPointError('Nonfinite action')
                o = env.step_all_agents(actions, lanes)
                boundaries = o['terminated'] | o['truncated']
                if recurrent is not None:
                    recurrent.reset(boundaries | o['scene_reset'][:,None])
                first = boundaries[lane,env.targets].copy()
                cells[tick], detail[tick] = capture_frame(o, env, actions, route)
                terms = o['rescore_terms']['DDR-v3'] if route == 'C_v4' else o['reward_terms']
                for name, value in terms.items():
                    if name not in components:
                        components[name] = np.zeros(active.shape, np.float64)
                    components[name][current] += value[current]
                lens[current] += 1
                current &= ~boundaries
            if current.any():
                raise ValueError('Unclosed first lifecycle')
            for (i,s), ident in identities.items():
                n = lens[i,s]
                row = first_life(ident, condition[i,s], cells[:n,i,s].astype(np.float64), dt)
                trace = detail[:n,i,s].copy()
                enrich_life(row, trace, route, dt)
                row.update({'component_'+key: float(v[i,s]) for key,v in components.items()})
                accumulated = row['ddr_v3_return'] if route == 'C_v4' else row['ddr_v4_return']
                if not np.isclose(sum(v[i,s] for v in components.values()), accumulated, atol=2e-5, rtol=1e-5):
                    raise ValueError('Reward terms do not add to total')
                rows.append(row)
                traces.append(trace)
        finally:
            env.close()
        print(f'{route} {step} {mode} {offset+len(group)}/{len(maps)} scenes, {len(rows)} cars', flush=True)

    targets = [r for r in rows if r['is_target']]
    outside = [r for r in rows if not r['starts_inside_goal_radius']]
    tout = [r for r in targets if not r['starts_inside_goal_radius']]
    if len(targets) != len(maps) or len({(r['scenario_id'],r['track_id']) for r in rows}) != len(rows):
        raise ValueError('Unpaired scenes or repeated track identifiers')
    if map_manifest is None and (len(rows),len(targets),len(tout)) != (1802,256,224):
        raise ValueError('Original validation denominator changed')
    if map_manifest and map_manifest.name == 'independent_validation.json' and len(rows) != 1691:
        raise ValueError('C_v5 independent denominator changed')
    data = dict(route=route, step=step, checkpoint_updates=step, checkpoint=str(checkpoint), mode=mode,
                evaluation_seed=EVAL_SEED, map_ids=maps, map_manifest=str(map_manifest or VAL_MAP_IDS_PATH),
                precision=precision, checkpoint_cost_budget=budget, training_cost_kind='frame',
                reward_discount=float(agent.discount), cost_discount=float(agent.cost_discount),
                policy=planner, condition_mode=cm, ppo_checkpoint=str(PPO_CHECKPOINT) if ppo is not None else None,
                ppo_agent_steps=PPO_RECORD['agent_steps'] if ppo is not None else None,
                definitions=dict(speed='pre-zero physical magnitude, averaged first by vehicle',
                                 average_speed_legacy='native post-step speed as in archived C_v4',
                                 rescore='All scores use a common pre-zero velocity snapshot and identical executed frames. DDR-v3 formula is not a replay of the historical ordering artifact.',
                                 planning_timing='Synchronized wall duration per 16-lane planner call containing active first-life targets. Excluding-first omits the first invocation for compilation.',
                                 planner_gate='Safe MPPI uses C_v4 AP and ADM. Budget is not a per-state threshold.',
                                 frame_order='Concatenate first lives in all_vehicles.csv order; starts and lengths are stored.'),
                dt=dt, elapsed_seconds=monotonic()-start, all_agents=summarize_lives(rows),
                all_outside=summarize_lives(outside), target_all=summarize_lives(targets),
                target_outside=summarize_lives(tout), planning=planning_summary(calls,decisions,False),
                target_outside_planning=planning_summary(calls,outside_decisions,True))
    for r in rows:
        for key in LEGACY_PLACEHOLDERS:
            del r[key]
    with TemporaryDirectory(dir=out) as temp:
        for name, population in ((all_csv, rows), (targets_csv, targets)):
            path = Path(temp)/name.name
            with path.open('w',newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(population[0]))
                writer.writeheader()
                writer.writerows(population)
            path.replace(name)
        trace_file = Path(temp)/archive.name
        samples = np.concatenate(traces)
        lengths = np.asarray([len(t) for t in traces])
        np.savez_compressed(trace_file, starts=np.cumsum(lengths)-lengths, lengths=lengths,
                            scenario_id=np.asarray([r['scenario_id'] for r in rows]),
                            track_id=np.asarray([r['track_id'] for r in rows]),
                            **dict(zip(FRAME_FIELDS, samples.T)))
        trace_file.replace(archive)
        atomic_write_json(dest, data)
    print(f"{route} {step} {mode} safe {data['all_agents']['n_safe_success']}/{len(rows)}, "
          f"outside {data['target_outside']['n_safe_success']}/{len(tout)}", flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--route', choices=('Global','Deadline','C_v4'), required=True)
    cli.add_argument('--checkpoint', type=Path, required=True)
    cli.add_argument('--step', type=int, choices=(50000,100000,150000,200000), required=True)
    cli.add_argument('--mode', choices=sorted(MODES), required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--map-manifest', type=Path)
    args = cli.parse_args()
    run(args.route, args.checkpoint.resolve(), args.step, args.mode, args.output.resolve(),
        args.map_manifest.resolve() if args.map_manifest else None)
