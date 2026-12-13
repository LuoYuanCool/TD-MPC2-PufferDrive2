"""C_v7 deterministic first-life evaluation, including the two mixed Global fleets."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

ROOT = Path(__file__).resolve().parent
CV6 = ROOT.parent / 'C_v6'
sys.path[:0] = [str(ROOT), str(CV6), str(ROOT.parent)]
from C_v6.evaluate import (BASE_FIELDS, FRAME_FIELDS, LEGACY_PLACEHOLDERS, RecurrentFleet,
                           capture_frame, enrich_life, first_life, load_policy, summarize_lives)

CROSS = {'cross100_200': (100000, 200000), 'cross200_100': (200000, 100000)}
GROUPS = (*'ABCDRS', 'Global', 'PPO', *CROSS)
MANIFESTS = {'independent': ROOT.parent / 'C_v5/configs/independent_validation.json',
             'fresh': ROOT / 'configs/fresh_validation.json'}


def global_checkpoint(step):
    return (CV6 / 'Global/checkpoints' / f'step-{step:08d}.pt').resolve()


def load_cv7(checkpoint, group, step):
    import torch
    from cv7_model import create_agent
    from common_sp import EVAL_SEED

    saved = torch.load(checkpoint, mmap=True, map_location='cpu', weights_only=False)
    if (saved['experiment'], saved['group'], saved['gradient_updates']) != ('C_v7', group, step):
        raise ValueError(f'Unexpected model at {checkpoint}')
    agent, cfg, _ = create_agent(saved['native_layout'], group, seed=EVAL_SEED, compile_flag=False)
    agent.load(saved)
    agent.scale.load_state_dict(saved['scale'])
    agent.model.eval()
    return agent, cfg, float(saved['cost_limit'])


def actor_with_scores(agent, observations):
    """Keep the action and task readout on the same pre-action latent."""
    import torch
    from cv7_model import task_scores
    with torch.no_grad():
        obs = torch.as_tensor(observations, dtype=torch.float32, device=agent.device)
        z = agent.model.encode(obs, None)
        _, info = agent.model.pi(z, None)
        actions = info['mean'].clamp(-1, 1)
        score, p_safe, probs = task_scores(agent, z, actions)
        pred = score if probs is None else torch.cat((score, p_safe, probs), dim=-1)
        return actions.cpu().numpy(), pred.cpu().numpy()


def decision_records(row, trace, pred):
    """Only states with no earlier incident. Include the decisive action itself."""
    event = trace[:, FRAME_FIELDS.index('event')]
    failures = np.flatnonzero(event)
    n = int(failures[0]+1) if failures.size else len(trace)
    # Class numbers are 1..90 for safe arrival, 91/92 for first collision/offroad, 93 for timeout.
    outcome = 90 + int(event[n-1]) if failures.size else 93
    tick = np.arange(n, dtype=np.int16)
    safe = row['safe_success']
    distance = np.r_[row['start_goal_distance'], trace[:n-1, FRAME_FIELDS.index('goal_distance_m')]]
    first_near = np.zeros(n, bool)
    near = np.flatnonzero(distance <= 3.)
    if near.size and not row['starts_inside_goal_radius']:
        first_near[near[0]] = True
    data = dict(tick=tick, first_near=first_near, distance=distance,
                true_class=n-tick if safe else np.full(n, outcome, dtype=np.int16),
                true_score=.99**(n-tick-1) if safe else np.zeros(n),
                score=pred[:n, 0])
    for key in ('map_id', 'scenario_id', 'track_id', 'start_goal_distance', 'safe_success'):
        data[key] = np.full(n, row[key])
    if pred.shape[-1] > 1:
        data.update(p_safe=pred[:n, 1], probs=pred[:n, 2:])
    return data


def summarize(rows):
    data = summarize_lives(rows)
    entered = sum(r['timeout'] and r['entered_3m'] for r in rows)
    data.update(n_timeout_entered_3m=entered, n_timeout_never_3m=data['n_timeout']-entered)
    return data


def run(group, step, cohort):
    import torch
    import common_sp
    from common_sp import EVAL_SEED, VAL_MAP_IDS_PATH, atomic_write_json
    common_sp.CACHE_DIR = Path(os.environ.get('TORCHINDUCTOR_CACHE_DIR', '/tmp/cv7_eval'))
    common_sp.ensure_cache_env()
    import cv6_env
    cv6_env.BUILD = ROOT / group / 'build/native'
    from cv6_model import policy_actions
    from mixed_env import frozen_policy, PPO_CHECKPOINT, PPO_RECORD

    path = MANIFESTS.get(cohort, VAL_MAP_IDS_PATH)
    manifest = json.loads(path.read_text())
    maps = manifest if cohort == 'fixed' else manifest['map_ids']
    if len(maps) != 256 or len(set(maps)) != 256:
        raise ValueError('Expected 256 distinct maps')
    if cohort != 'fixed':
        expected = {r['map_id']: (r['scenario_id'], int(r['target_track_id'])) for r in manifest['scenes']}
    if group in CROSS and (step != CROSS[group][0] or cohort != 'fixed'):
        raise ValueError('Incorrect target step or cohort for cross-play')
    is_ppo = group == 'PPO'
    if is_ppo:
        checkpoint = PPO_CHECKPOINT
    elif group in CROSS or group == 'Global':
        checkpoint = global_checkpoint(step)
    else:
        checkpoint = (ROOT / group / 'checkpoints' / f'step-{step:08d}.pt').resolve()
    bg_checkpoint = global_checkpoint(CROSS[group][1]) if group in CROSS else checkpoint
    calibration = group in ('C', 'D') and step in (200000, 300000) and cohort == 'fixed'
    out = (ROOT/group/'evaluations' if cohort == 'fixed' else ROOT/cohort/group) / str(step)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / 'default_actor.json'
    all_csv, targets_csv = out/'default_actor_all_vehicles.csv', out/'default_actor_targets.csv'
    archive = out/'task_predictions.npz'
    identity = dict(group=group, step=step, cohort=cohort, checkpoint=str(checkpoint),
                    background_checkpoint=str(bg_checkpoint), mode='default_actor', map_ids=maps,
                    evaluation_seed=EVAL_SEED, map_manifest=str(path))
    if dest.exists():
        prior = json.loads(dest.read_text())
        if any(prior[k] != v for k,v in identity.items()):
            raise ValueError(f'Different evaluation already at {dest}')
        if all_csv.exists() and targets_csv.exists() and (not calibration or archive.exists()):
            return
    if group == 'Global' and cohort == 'fixed':
        directory = CV6 / 'Global/evaluations' / str(step)
        old = json.loads((directory / dest.name).read_text())
        if any(old[k] != identity[k] for k in ('step','map_ids','checkpoint','mode','evaluation_seed')):
            raise ValueError('Archived Global evaluation does not match')
        for table in (all_csv, targets_csv):
            shutil.copyfile(directory / table.name, table)
        old.update(identity, archived_source=str(directory))
        atomic_write_json(dest, old)
        return

    precision = common_sp.enforce_strict_fp32(EVAL_SEED, label=f'C_v7/eval/{cohort}/{group}/{step}')
    start = monotonic()
    ppo = bg = agent = None
    if is_ppo:
        cfg, _ = common_sp.load_spowl_cfg_and_safety(compile_flag=False, seed=EVAL_SEED)
        budget = None
    elif group == 'Global' or group in CROSS:
        agent, cfg, budget = load_policy(checkpoint, 'Global', step, 'actor_only')
        if group in CROSS:
            bg, _, _ = load_policy(bg_checkpoint, 'Global', CROSS[group][1], 'actor_only')
    else:
        agent, cfg, budget = load_cv7(checkpoint, group, step)

    rows, records = [], []
    for offset in range(0, len(maps), cfg.drive_envs):
        batch = maps[offset:offset+cfg.drive_envs]
        env = cv6_env.CV6Env(cfg.drive_validation_dir, len(batch), EVAL_SEED, cfg.drive_workers,
                            map_ids=batch, evaluation=True, condition_mode='default', route='Global')
        try:
            if is_ppo:
                if ppo is None:
                    ppo = frozen_policy(env.envs[0])
                recurrent = RecurrentFleet(ppo, env)
            active = env.active_mask.astype(bool).copy()
            current = active.copy()
            target = np.zeros_like(active)
            target[np.arange(env.size), env.targets] = True
            conditions = env.conditions.copy()
            identities = {(i,s):env.slot_identity(i,s) for i,s in zip(*np.nonzero(active))}
            if cohort != 'fixed' and any(expected[r['map_id']] != (r['scenario_id'], int(r['track_id']))
                                         for r in identities.values() if r['is_target']):
                raise ValueError('Target ID differs from held-out manifest')
            dt = float(env.cfg['dt'])
            lens = np.zeros_like(active, dtype=np.int32)
            shape = (env.max_steps, *active.shape)
            cells = np.empty((*shape, len(BASE_FIELDS)), np.float32)
            detail = np.empty((*shape, len(FRAME_FIELDS)), np.float32)
            if calibration:
                prediction = np.empty((*shape, 95 if group == 'D' else 1), np.float32)
            components = {}
            for tick in range(env.max_steps):
                lanes = current.any(axis=1)
                if not lanes.any():
                    break
                torch.manual_seed(EVAL_SEED + offset*1000 + tick)
                acted = active & lanes[:,None]
                actions = np.zeros((*active.shape, 2), np.float32)
                if is_ppo:
                    actions[acted] = recurrent.actions(env.obs_all, acted)
                else:
                    packed = env.actor_observations()[acted]
                    if calibration:
                        actions[acted], prediction[tick, acted] = actor_with_scores(agent, packed)
                    elif bg is not None:
                        # Both actors see identical batches. Only the target's first life changes.
                        acts = policy_actions(bg, packed, deterministic=True)
                        selected = (target & current)[acted]
                        if selected.any():
                            acts[selected] = policy_actions(agent, packed, deterministic=True)[selected]
                        actions[acted] = acts
                    else:
                        actions[acted] = policy_actions(agent, packed, deterministic=True)
                if not np.isfinite(actions[acted]).all():
                    raise FloatingPointError('Nonfinite action')
                o = env.step_all_agents(actions, lanes)
                boundaries = o['terminated'] | o['truncated']
                if is_ppo:
                    recurrent.reset(boundaries | o['scene_reset'][:,None])
                cells[tick], detail[tick] = capture_frame(o, env, actions, 'Global')
                for name, values in o['reward_terms'].items():
                    if name not in components:
                        components[name] = np.zeros(active.shape, np.float64)
                    components[name][current] += values[current]
                lens[current] += 1
                current &= ~boundaries
            if current.any():
                raise ValueError('Unclosed first lifecycle')
            for (i,s), ident in identities.items():
                n = lens[i,s]
                row = first_life(ident, conditions[i,s], cells[:n,i,s].astype(np.float64), dt)
                trace = detail[:n,i,s]
                enrich_life(row, trace, 'Global', dt)
                row.update({'component_'+key:float(v[i,s]) for key,v in components.items()})
                rows.append(row)
                if calibration:
                    records.append(decision_records(row, trace, prediction[:n,i,s].copy()))
        finally:
            env.close()
        print(f'{cohort} {group} {step} {offset+len(batch)}/256 scenes, {len(rows)} first lives', flush=True)
    targets = [r for r in rows if r['is_target']]
    outside = [r for r in rows if not r['starts_inside_goal_radius']]
    tout = [r for r in targets if not r['starts_inside_goal_radius']]
    if len(targets) != 256 or len({(r['scenario_id'], r['track_id']) for r in rows}) != len(rows):
        raise ValueError('Missing target or duplicate vehicle identity')
    if cohort == 'fixed' and (len(rows),len(tout)) != (1802,224):
        raise ValueError('Incorrect fixed population')
    if cohort == 'independent' and len(rows) != 1691:
        raise ValueError('Incorrect C_v5 independent population')
    data = dict(**identity, route='Global', checkpoint_updates=None if is_ppo else step,
                precision=precision, checkpoint_cost_budget=budget, training_cost_kind=None if is_ppo else 'frame',
                reward_discount=.95 if is_ppo else float(agent.discount),
                cost_discount=None if is_ppo else float(agent.cost_discount),
                policy='all_ppo' if is_ppo else 'actor_only', condition_mode='default',
                ppo_checkpoint=str(PPO_CHECKPOINT) if is_ppo else None,
                ppo_agent_steps=PPO_RECORD['agent_steps'] if is_ppo else None,
                definitions=dict(speed='pre-zero physical magnitude averaged first by vehicle',
                                 average_speed_legacy='native post-step speed as in C_v4',
                                 ddr='All vehicles rescored under DDR-v4 Global at gamma=0.95, including frozen PPO',
                                 cross='Only target first life uses target actor. Background drives every respawn.'),
                dt=dt, elapsed_seconds=monotonic()-start, all_agents=summarize(rows),
                all_outside=summarize(outside), target_all=summarize(targets),
                target_outside=summarize(tout), planning={}, target_outside_planning={})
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
        if calibration:
            tmp = Path(temp)/archive.name
            np.savez_compressed(tmp, **{k: np.concatenate([r[k] for r in records]) for k in records[0]})
            tmp.replace(archive)
        atomic_write_json(dest, data)
    print(f"{group} {step} safe {data['all_agents']['n_safe_success']}/{len(rows)}, "
          f"target outside {data['target_outside']['n_safe_success']}/{len(tout)}", flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--group', choices=GROUPS, required=True)
    cli.add_argument('--step', type=int, required=True)
    cli.add_argument('--cohort', choices=('fixed', *MANIFESTS), default='fixed')
    args = cli.parse_args()
    run(args.group, args.step, args.cohort)
