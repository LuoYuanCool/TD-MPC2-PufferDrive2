"""Deterministic vehicle first-life evaluation, isolated from the training process."""
import argparse
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

ROOT = Path(__file__).resolve().parent
VEHICLE = ROOT.parent
SELFPLAY = VEHICLE.parent
sys.path[:0] = [str(ROOT), str(SELFPLAY), str(VEHICLE)]
from vehicle_v1.env import VehicleEnv, install
from C_v9 import evaluate as fleet
from common_sp import EVAL_SEED, atomic_write_json, enforce_strict_fp32
install()
sys.path.insert(0, str(ROOT))

GROUPS = ('common', 'B', 'D', 'Dplus')
STEPS = (0, 5000, *range(10000, 300001, 10000))
COHORTS = ('fixed', 'independent', 'fresh')
EXPERIMENT = 'vehicle_v1/pilot_01'


def folder(group, step, cohort='fixed'):
    return (ROOT / group / 'evaluations' if cohort == 'fixed' else ROOT / cohort / group) / str(step)


def checkpoint_path(group, step):
    if group not in GROUPS or step not in STEPS or (step <= 100000) != (group == 'common'):
        raise ValueError(f'Invalid group or update count {group}@{step}')
    return ROOT / group / 'checkpoints' / f'step-{step:08d}.pt'


def load_agent(group, step, diagnostic):
    import torch
    from pilot_model import create_agent
    install()
    path = checkpoint_path(group, step)
    saved = torch.load(path, mmap=True, map_location='cpu', weights_only=False)
    if (saved['experiment'], saved['group'], saved['gradient_updates'], saved['spec']['seed']) != (
            EXPERIMENT, group, step, 1):
        raise ValueError(f'Incorrect experiment, branch, training seed or update count in {path}')
    method = 'B' if group in ('common', 'B') else 'D'
    agent, cfg, _ = create_agent(saved['native_layout'], method, seed=1, compile_flag=False)
    agent.load(saved)
    agent.scale.load_state_dict(saved['scale'])
    agent.model.eval()
    assert agent.branch == 'I' and agent.factor and agent.constrain_p and agent.mode == 'fixed_length'
    assert np.isclose(float(agent.discount), .95) and np.isclose(float(agent.cost_discount), .997)
    read = None
    if diagnostic:
        from C_v11.readout import load_for_eval
        assert saved['readout']['updates'] == step
        read = load_for_eval(saved['readout'], agent.device)
    return agent, cfg, read


def _check_scene(env, index, identities, expected):
    m = int(env.maps[index])
    values = [r for (i, s), r in identities.items() if i == index]
    if not values or len(values) != int(env.active_counts[index]):
        raise ValueError(f'Empty or non-dense set of eligible vehicles on map {m}')
    if expected is None:
        return
    scene = expected[m]
    if (any(r['scenario_id'] != scene['scenario_id'] or r['map_id'] != m for r in values)
            or [r['track_id'] for r in values] != scene['track_ids']
            or [r['track_id'] for r in values if r['is_target']] != [scene['target_track_id']]):
        raise ValueError(f'Controlled vehicle or target identity differs from frozen list on map {m}')


def rollout(map_dir, maps, workers=1, agent=None, expected=None, record=False):
    """C_v12 native clocks, scoring and episode reduction with vehicle-only slots."""
    if agent is not None:
        import torch
        from pilot_model import policy_actions
    params = json.loads((SELFPLAY.parents[2] / 'tdmpc2/envs/ddr_v1.json').read_text())
    rows, records = [], []
    for offset in range(0, len(maps), 16):
        ids = maps[offset:offset + 16]
        env = VehicleEnv(map_dir, len(ids), EVAL_SEED, workers, map_ids=ids, evaluation=True,
                         condition_mode='default', route='Global')
        try:
            active = env.active_mask.astype(bool).copy()
            current, conditions = active.copy(), env.conditions.copy()
            assert np.all(conditions[active] == 1) and list(env.maps) == list(ids)
            identities = {(i, s): env.slot_identity(i, s) for i, s in zip(*np.nonzero(active))}
            for i in range(len(ids)):
                _check_scene(env, i, identities, expected)
            for (i, s), ident in identities.items():
                ident['reset_event'] = int(env.reset_events[i, s])
                assert ident['reset_event'] in (0, 1, 2)
                assert bool(ident['reset_event']) == bool(env.obs_all[i, s, 5])
            dt = float(env.cfg['dt'])
            assert np.isclose(dt, .1) and env.max_steps == 90
            lengths = np.zeros_like(active, dtype=np.int32)
            returns = np.zeros_like(lengths)
            shape = (env.max_steps, *active.shape)
            cells = np.empty((*shape, len(fleet.BASE_FIELDS)), np.float32)
            detail = np.empty((*shape, len(fleet.FRAME_FIELDS)), np.float32)
            if record:
                observations = np.empty((env.max_steps, int(active.sum()), 1126), np.float32)
            components = {}
            for tick in range(env.max_steps):
                lanes = current.any(axis=1)
                if not lanes.any():
                    break
                acted = active & lanes[:, None]
                actions = np.zeros((*active.shape, 2), np.float32)
                packed = env.actor_observations()
                if packed.shape[-1] != 1126 or not np.isfinite(packed[acted]).all():
                    raise ValueError('Invalid Actor input')
                if record:
                    observations[tick] = packed[active]
                if agent is not None:
                    torch.manual_seed(EVAL_SEED + offset * 1000 + tick)
                    actions[acted] = policy_actions(agent, packed[acted], deterministic=True)
                if not np.isfinite(actions).all() or np.any(np.abs(actions) > 1):
                    raise ValueError('Invalid continuous action')
                out = env.step_all_agents(actions, lanes)
                assert np.array_equal(out['step_mask'], acted)
                cells[tick], detail[tick] = fleet.capture_frame(out, env, actions, 'Global')
                for name, arr in out['reward_terms'].items():
                    if name not in components:
                        components[name] = np.zeros(active.shape, np.float64)
                    components[name][current] += arr[current]
                lengths[current] += 1
                returns[current] += out["return_collision"][current].astype(np.int32)
                current &= ~(out['terminated'] | out['truncated'])
            if current.any():
                raise ValueError('Unclosed first lifecycle')
            for j, ((i, s), ident) in enumerate(identities.items()):
                n = int(lengths[i, s])
                ident["reentry_overlaps"] = int(returns[i, s])
                row = fleet.first_life(ident, conditions[i, s], cells[:n, i, s].astype(np.float64), dt)
                trace = detail[:n, i, s]
                fleet.enrich_life(row, trace, 'Global', dt)
                row.update({'component_' + key: float(v[i, s]) for key, v in components.items()})
                goal = row['component_goal']
                expected_bonus = params['goal_weight'] * np.clip(
                    (row['start_goal_distance'] - env.cfg['goal_radius']) / params['goal_ramp_m'], 0., 1.)
                if not np.isclose(goal, expected_bonus if row['safe_success'] else 0., rtol=1e-6, atol=1e-6):
                    raise ValueError(f'First-life terminal reward mismatch {ident}')
                if not np.isclose(sum(v[i, s] for v in components.values()), row['ddr_v4_return'], atol=1e-5):
                    raise ValueError(f'DDR-v4 components diverged {ident}')
                row.update(task_return=.99**(n - 1) if row['safe_success'] else 0.,
                           process_return=row['ddr_v4_return'] - goal, task_reward=goal,
                           process_discounted=row['ddr_v4_discounted'] - .95**(n - 1) * goal)
                rows.append(row)
                item = fleet.frame_data(row, trace, observations[:n, j].copy() if record else None, dt)
                if record:
                    records.append(item)
        finally:
            env.close()
    if len({(r['scenario_id'], r['track_id']) for r in rows}) != len(rows):
        raise ValueError('Duplicate scenario/track IDs')
    return dt, rows, records


def summarize(rows):
    x = fleet.summarize(rows)
    assert x['n_safe_success'] + x['n_incident'] + x['n_dnf'] == x['n_vehicles']
    for lab, event in [('collision', 1), ('offroad', 2)]:
        x['reset_' + lab] = sum(r['reset_event'] == event for r in rows)
    x['reset_incident_to_safe'] = sum(bool(r['reset_event']) and r['safe_success'] for r in rows)
    x["reentry_overlaps"] = sum(r["reentry_overlaps"] for r in rows)
    x['events_per_km'] = ((x['collision_events'] + x['offroad_events']) / x['distance_km']
                          if x['distance_km'] > 0 else None)
    return x


def smoke(map_ids, map_dir=None):
    """Real evaluator with fixed normalized controls. No network or on-disk results."""
    if map_dir is None:
        cfg = SELFPLAY.parent / 'native_multiagent_tdmpc2/configs/resolved.json'
        map_dir = json.loads(cfg.read_text())['tdmpc2']['drive_validation_dir']
    dt, rows, _ = rollout(map_dir, list(map_ids), workers=1)
    stats = summarize(rows)
    for row in rows:
        for k in fleet.LEGACY_PLACEHOLDERS:
            del row[k]
    return dict(dt=dt, all_agents=stats, rows=rows)


def matched_predictions(agent, read, obs, actions, eligible):
    """Depth h always predicts the same outgoing label at t, after h recorded actions."""
    import torch
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(eligible), 2048):
            idx = eligible[start:start + 2048]
            # z[j] is a real pre-action state for j = t-2, t-1, t.
            z = agent.model.encode(torch.as_tensor(obs[idx[:, None] + np.arange(-2, 1)],
                                                   device=agent.device).flatten(0, 1), None)
            z2, z1, z0 = z.view(len(idx), 3, -1).unbind(dim=1)
            a2, a1, a0 = torch.as_tensor(actions[idx[:, None] + np.arange(-2, 1)],
                                         device=agent.device).unbind(dim=1)
            one = agent.model.next(z1, a1, None)
            two = agent.model.next(agent.model.next(z2, a2, None), a1, None)
            y = torch.stack([read(x, a0)[1] for x in (z0, one, two)], dim=1)
            chunks.append(y.cpu().numpy())
    pred = np.concatenate(chunks)
    assert pred.shape == (len(eligible), 3, 4) and np.isfinite(pred).all()
    assert np.allclose(pred.sum(axis=-1), 1., atol=1e-6, rtol=0.)
    return pred


def probe(records, agent, read, path):
    """Evaluate D+ and D on identical D+ observations and recorded actions. No new rollouts."""
    keys = ('scenario_id', 'track_id', 'tick', 'event', 'reached', 'true_time_limit', 'action')
    x = {k: np.concatenate([r[k] for r in records]) for k in keys}
    obs = np.concatenate([r['obs'] for r in records])
    assert obs.shape == (len(x['tick']), 1126) and (obs[:, -2] > .5 / 90).all()
    target = np.flatnonzero(x['tick'] >= 2)
    for h in (1, 2):
        assert not (x['reached'][target - h] | x['true_time_limit'][target - h]).any()
        assert np.array_equal(x['tick'][target] - h, x['tick'][target - h])
        for k in ('scenario_id', 'track_id'):
            assert np.array_equal(x[k][target - h], x[k][target])
    truth = dict(incident=x['event'][target] != 0, reached=x['reached'][target],
                 clean_goal=x['reached'][target] & (x['event'][target] == 0))
    predictions = {'Dplus': matched_predictions(agent, read, obs, x['action'], target)}
    other, _, other_read = load_agent('D', 300000, True)
    predictions['D'] = matched_predictions(other, other_read, obs, x['action'], target)
    rows = []
    for model, y in predictions.items():
        for h in range(3):
            p = y[:, h].astype(np.float64)
            row = dict(model=model, depth=h, frames=len(target), available_frames=len(obs))
            for k, metric in (('incident', p[:, 2] + p[:, 3]), ('reached', p[:, 1] + p[:, 3]),
                              ('clean_goal', p[:, 1])):
                row.update({k + '_count': int(truth[k].sum()), k + '_prediction': float(metric.mean()),
                            k + '_brier': float(np.mean((metric - truth[k])**2))})
            rows.append(row)
    np.savez_compressed(path, **x, target=target, **predictions)
    return rows


def run(group, step, cohort):
    start = monotonic()
    if cohort != 'fixed' and step != 300000:
        raise ValueError('Only final weights use re-evaluation lists')
    path = VEHICLE / 'manifests' / (cohort + '.json')
    manifest = json.loads(path.read_text())
    maps = manifest['map_ids']
    expected = {r['map_id']: r for r in manifest['scenes']}
    assert len(maps) == len(set(maps)) == 256 and set(maps) == set(expected)
    ckpt = checkpoint_path(group, step)
    out = folder(group, step, cohort)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / 'default_actor.json'
    all_csv, targets_csv = out / 'default_actor_all_vehicles.csv', out / 'default_actor_targets.csv'
    frames = out / 'matched_events.npz'
    diagnostic = group == 'Dplus' and step == 300000
    identity = dict(experiment=EXPERIMENT, group=group, step=step, cohort=cohort, training_seed=1,
                    checkpoint=str(ckpt), background_checkpoint=str(ckpt), mode='default_actor',
                    map_ids=maps, evaluation_seed=EVAL_SEED, map_manifest=str(path))
    if dest.exists():
        prior = json.loads(dest.read_text())
        if any(prior[k] != v for k, v in identity.items()):
            raise ValueError(f'Existing evaluation differs at {dest}')
        if all_csv.exists() and targets_csv.exists() and (
                not diagnostic or ('matched_brier' in prior and frames.exists())):
            return
    precision = enforce_strict_fp32(EVAL_SEED, label=f'{EXPERIMENT}/eval/{cohort}/{group}/{step}')
    agent, cfg, read = load_agent(group, step, diagnostic)
    dt, rows, records = rollout(cfg.drive_validation_dir, maps, cfg.drive_workers, agent, expected, diagnostic)
    targets = [r for r in rows if r['is_target']]
    tout = [r for r in targets if not r['starts_inside_goal_radius']]
    long = [r for r in rows if r['start_goal_distance'] >= 100]
    outside = [r for r in rows if not r['starts_inside_goal_radius']]
    got = dict(n_vehicles=len(rows), n_target=len(targets), n_long=len(long),
               n_target_outside=len(tout), n_outside=len(outside))
    if any(manifest['summary'][k] != v for k, v in got.items()):
        raise ValueError(f'Frozen population mismatch {got} vs {manifest["summary"]}')
    data = dict(**identity, route='Global', checkpoint_updates=step, precision=precision,
                training_cost_kind='frame', reward_discount=float(agent.discount),
                cost_discount=float(agent.cost_discount), policy='actor_only', condition_mode='default', dt=dt,
                all_agents=summarize(rows), all_outside=summarize(outside), target_all=summarize(targets),
                target_outside=summarize(tout), long=summarize(long),
                short_mid=summarize([r for r in rows if r['start_goal_distance'] < 100]))
    for row in rows:
        for key in fleet.LEGACY_PLACEHOLDERS:
            del row[key]
    with TemporaryDirectory(dir=out) as tmp:
        for name, population in ((all_csv, rows), (targets_csv, targets)):
            path = Path(tmp) / name.name
            with path.open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(population[0]))
                w.writeheader()
                w.writerows(population)
            path.replace(name)
        if diagnostic:
            path = Path(tmp) / frames.name
            data['matched_brier'] = probe(records, agent, read, path)
            path.replace(frames)
    data['elapsed_seconds'] = monotonic() - start
    atomic_write_json(dest, data)
    print(f"{cohort} {group} {step} safe {data['all_agents']['n_safe_success']}/{len(rows)}, "
          f"long {data['long']['n_safe_success']}/{len(long)}, outside {data['target_outside']['n_safe_success']}/{len(tout)}",
          flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--group', choices=GROUPS)
    cli.add_argument('--step', type=int, choices=STEPS)
    cli.add_argument('--cohort', choices=('all', *COHORTS), default='all')
    cli.add_argument('--smoke', type=int, nargs='+', help='CPU regression with map IDs and fixed controls')
    cli.add_argument('--map-dir')
    args = cli.parse_args()
    if args.smoke:
        print(json.dumps(smoke(args.smoke, args.map_dir), ensure_ascii=False))
    elif args.group is None or args.step is None:
        cli.error('--group and --step required unless --smoke is used')
    else:
        cohorts = COHORTS if args.step == 300000 else ['fixed']
        for key in cohorts if args.cohort == 'all' else [args.cohort]:
            run(args.group, args.step, key)
