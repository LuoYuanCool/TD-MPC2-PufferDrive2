"""C_v13 deterministic first-life fleet evaluations. No training-state objects are shared."""
import argparse
import subprocess
import csv
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from C_v9 import evaluate as fleet
from C_v9.evaluate import MANIFESTS, N_CARS, LEGACY_PLACEHOLDERS, FRAME_FIELDS, summarize
from common_sp import EVAL_SEED, VAL_MAP_IDS_PATH, atomic_write_json
sys.path.insert(0, str(ROOT))

GROUPS = ('D1','B1','B2','D2','D3','B3')
STEPS = (0, 5000, *range(10000, 300001, 10000))
EARLY = (5000, 10000, 50000)
PROBES = (*EARLY, 100000, 200000, 300000)


def checkpoint_path(group, step):
    if group not in GROUPS or step not in STEPS:
        raise ValueError(f'Invalid group or clock {group}@{step}')
    return ROOT / group / 'checkpoints' / f'step-{step:08d}.pt'


def load_agent(group, step, diagnostic):
    from cv13_model import create_agent
    checkpoint = checkpoint_path(group, step)
    saved = torch.load(checkpoint, mmap=True, map_location='cpu', weights_only=False)
    seed = int(group[1])
    if (saved['experiment'], saved['group'], saved['gradient_updates'], saved['spec']['seed']) != (
            'C_v13', group, step, seed):
        raise ValueError(f'Incorrect experiment, branch, training seed or clock in {checkpoint}')
    agent, cfg, _ = create_agent(saved['native_layout'], group[0], seed=seed, compile_flag=False)
    agent.load(saved)
    agent.scale.load_state_dict(saved['scale'])
    agent.model.eval()
    assert agent.branch == 'I' and agent.factor and agent.constrain_p and agent.mode == 'fixed_length'
    read = None
    if diagnostic:
        sys.path.insert(0, str(ROOT))
        from readout import load_for_eval
        assert saved['readout']['updates'] == step
        read = load_for_eval(saved['readout'], agent.device)
    return agent, cfg, read


def folder(group, step, cohort='fixed', root=ROOT):
    return (root / group / 'evaluations' if cohort == 'fixed' else root / cohort / group) / str(step)


def setup(label):
    import common_sp, cv6_env
    common_sp.CACHE_DIR = Path(os.environ['TORCHINDUCTOR_CACHE_DIR'])
    common_sp.ensure_cache_env()
    cv6_env.ROOT = ROOT
    cv6_env.BUILD = ROOT / 'build/native'
    return common_sp.enforce_strict_fp32(EVAL_SEED, label=label)


_base_frames = fleet.frame_data


def readout_frames(row, trace, obs, dt):
    """Extend C_v9's native observations and summaries without changing the simulator loop."""
    record = _base_frames(row, trace, obs, dt)
    first = row['first_incident_tick']
    code = int(trace[first, FRAME_FIELDS.index('event')]) if first >= 0 else 0
    for name, kind in (('collision', 1), ('offroad', 2)):
        # Distinguish first-ever incident (mutually exclusive) from first event of each type.
        n = int(row[name + '_events'])
        row['first_incident_' + name] = int(code == kind)
        row['repeat_incident_' + name] = n - int(code == kind)
        row['first_' + name + '_events'] = int(n > 0)
        row['repeat_' + name + '_events'] = max(0, n - 1)
    assert row['repeat_incident_collision'] + row['repeat_incident_offroad'] == row['repeat_events']
    assert np.isclose(dt, .1)
    for remaining in (3, 1):
        # State after 60 or 80 actual actions. A completed life never provides a fake observation.
        elapsed = 90 - round(remaining / dt)
        reached = len(trace) <= elapsed
        if reached and not row['success']:
            raise ValueError('Truncation before the nominal 90-step deadline')
        row[f'reached_at_{remaining}s_left'] = reached
        for name, field in [('distance', 'goal_distance_m'), ('speed', 'speed')]:
            row[f'{name}_at_{remaining}s_left'] = (
                None if reached else float(trace[elapsed - 1, FRAME_FIELDS.index(field)]))
    if record is None:
        return
    reward = trace[:, FRAME_FIELDS.index('ddr_v4_global')].copy()
    if not record['reached'][-1] and row['component_goal'] != 0:
        raise ValueError('Unaligned goal reward')
    reward[-1] -= row['component_goal']
    record['drive_true'] = reward
    return record


def save_reference(records, path, seed, step, size=4096):
    """Uniform no-replacement decision sample, regardless of how long a trajectory lasts."""
    lengths = np.array([len(r['tick']) for r in records])
    ends = lengths.cumsum()
    rng = np.random.default_rng([EVAL_SEED, seed, step])
    idx = np.sort(rng.choice(ends[-1], size=min(ends[-1], size), replace=False))
    vehicle = ends.searchsorted(idx, side='right')
    tick = idx - (ends - lengths)[vehicle]
    valid = tick[:, None] + np.arange(4) < lengths[vehicle, None]
    keys = ('obs', 'action', 'drive_true', 'event', 'reached', 'true_time_limit', 'clean_before')
    data = {}
    for k in keys:
        a = records[0][k]
        data[k] = np.zeros((*valid.shape, *a.shape[1:]), dtype=a.dtype)
    for i, (j, start) in enumerate(zip(vehicle, tick)):
        n = int(valid[i].sum())
        for k in keys:
            data[k][i, :n] = records[j][k][start:start+n]
    assert not (valid[:, 1:] & (data['reached'] | data['true_time_limit'])[:, :-1]).any()
    assert np.all(data['obs'][valid][:, -2] > .5/90)
    ids = {k: np.asarray([records[j][k][t] for j, t in zip(vehicle, tick)])
           for k in ('scenario_id', 'track_id', 'map_id')}
    np.savez_compressed(path, **ids, tick=tick, valid=valid, seed=seed, step=step, **data)
    return dict(frames=int(ends[-1]), selected=len(idx), valid_by_horizon=valid.sum(0).tolist(),
                vehicles=len(set(vehicle)), sampling='uniform first-life decision anchors, no replacement',
                seed_sequence=[EVAL_SEED, seed, step], file=path.name)


def readout_metrics(y, reward, classes):
    y = np.asarray(y, np.float64)
    if not np.isfinite(y).all() or not np.allclose(y[:, 1:].sum(1), 1., atol=1e-6, rtol=0):
        raise FloatingPointError('Nonfinite prediction or malformed joint events')
    def event_stats(prob, truth):
        return dict(pred=float(prob.mean()), true=float(truth.mean()), positive=int(truth.sum()),
                    brier=float(np.square(prob - truth).mean()))
    return dict(frames=len(y), drive_mae=float(np.abs(y[:, 0] - reward).mean()),
                drive_pred=float(y[:, 0].mean()), drive_true=float(reward.mean(dtype=np.float64)),
                incident=event_stats(y[:, 3] + y[:, 4], classes >= 2),
                safe_goal=event_stats(y[:, 2], classes == 1))


@torch.inference_mode()
def score_readout(agent, read, records, path):
    """All real first-life decisions including the last action and post-incident states."""
    names = ('scenario_id', 'track_id', 'tick', 'action', 'drive_true', 'event',
             'reached', 'true_time_limit', 'clean_before')
    x = {name: np.concatenate([r[name] for r in records]) for name in names}
    obs = np.concatenate([r['obs'] for r in records])
    assert obs.shape == (len(x['tick']), 1126)
    assert np.all(obs[:, -2] > .5 / 90)
    classes = 2 * (x['event'] != 0).astype(np.uint8) + x['reached'].astype(np.uint8)
    chunks = []
    for j in range(0, len(obs), 2048):
        sl = slice(j, j + 2048)
        z = agent.model.encode(torch.as_tensor(obs[sl], device=agent.device), None)
        a = torch.as_tensor(x['action'][sl], device=agent.device)
        reward, p = read(z, a)
        chunks.append(torch.cat([reward, p], dim=-1).cpu().numpy())
    y = np.concatenate(chunks)
    metrics = readout_metrics(y, x['drive_true'], classes)
    np.savez_compressed(path, **x, drive_pred=y[:, 0], joint_probs=y[:, 1:], joint_class=classes)
    return dict(**metrics, weighting='all first-life decision frames equally, including post-incident',
                classes=['no incident, no goal', 'no incident, goal', 'incident, no goal', 'incident, goal'])


def run(group, step, cohort):
    start = monotonic()
    if cohort != 'fixed' and step != 300000:
        raise ValueError('Only final weights use the two re-evaluation cohorts')
    path = MANIFESTS.get(cohort, VAL_MAP_IDS_PATH)
    manifest = json.loads(path.read_text())
    maps = manifest if cohort == 'fixed' else manifest['map_ids']
    assert len(maps) == len(set(maps)) == 256
    expected = None
    if cohort != 'fixed':
        expected = {r['map_id']: (r['scenario_id'], int(r['target_track_id'])) for r in manifest['scenes']}
    checkpoint = checkpoint_path(group, step)
    out = folder(group, step, cohort)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / 'default_actor.json'
    all_csv, targets_csv = out / 'default_actor_all_vehicles.csv', out / 'default_actor_targets.csv'
    diagnostic = group[0] != 'R' and step in PROBES
    reference = group[0] == 'R' and step in EARLY
    frames, sample = out / 'readout_frames.npz', out / 'reference.npz'
    identity = dict(experiment='C_v13', architecture='V9-D', group=group, step=step, cohort=cohort,
                    training_seed=int(group[1]), checkpoint=str(checkpoint), background_checkpoint=str(checkpoint),
                    mode='default_actor', map_ids=maps, evaluation_seed=EVAL_SEED, map_manifest=str(path))
    if dest.exists():
        prior = json.loads(dest.read_text())
        if any(prior[k] != v for k, v in identity.items()):
            raise ValueError(f'Previous evaluation differs at {dest}')
        if (all_csv.exists() and targets_csv.exists()
                and (not diagnostic or ('readout' in prior and frames.exists()))
                and (not reference or ('reference' in prior and sample.exists()))):
            return
    # ZERO-CHECK
    # Reuse only if the deployment tensors of the same-seed 0K models agree exactly.
    if step==0:
        import shutil
        other=('B' if group[0]=='D' else 'D')+group[1:]
        parent=folder(other,0)
        marker=parent/'default_actor.json'
        if marker.is_file():
            baseline=json.loads(marker.read_text())
            assert baseline['experiment']=='C_v13' and baseline['training_seed']==int(group[1])
            def policy(g):
                ck=torch.load(checkpoint_path(g,0),weights_only=False,map_location='cpu',mmap=True)
                assert ck['gradient_updates']==0 and ck['group']==g and ck['experiment']=='C_v13'
                return {k:v for k,v in ck['model'].items() if k.startswith(('_encoder.','_pi.'))}
            left,right=policy(group),policy(other)
            assert any(k.startswith('_encoder.') for k in left) and any(k.startswith('_pi.') for k in left)
            if left.keys()==right.keys() and all(torch.equal(left[k],right[k]) for k in left):
                for path in [all_csv, targets_csv]:
                    shutil.copyfile(parent/path.name,path)
                baseline.update(identity)
                baseline.update(shared_from=other,elapsed_seconds=monotonic()-start)
                atomic_write_json(dest,baseline)
                print('Shared 0K official evaluation',group,'from',other,flush=True)
                return
    precision = setup(f'C_v13/eval/{cohort}/{group}/{step}')
    agent, cfg, read = load_agent(group, step, diagnostic)
    with patch.object(fleet, 'frame_data', readout_frames):
        dt, rows, records = fleet._rollout(agent, cfg, maps, expected, diagnostic or reference)
    targets = [r for r in rows if r['is_target']]
    tout = [r for r in targets if not r['starts_inside_goal_radius']]
    long = [r for r in rows if r['start_goal_distance'] >= 100]
    if (len(rows) != N_CARS[cohort] or len(targets) != 256
            or len({(r['scenario_id'], r['track_id']) for r in rows}) != len(rows)
            or (cohort == 'fixed' and (len(tout), len(long)) != (224, 272))):
        raise ValueError('First-life vehicle population differs')
    data = dict(**identity, route='Global', checkpoint_updates=step, precision=precision, training_cost_kind='frame',
                reward_discount=float(agent.discount), cost_discount=float(agent.cost_discount),
                policy='actor_only', condition_mode='default', dt=dt, all_agents=summarize(rows),
                all_outside=summarize([r for r in rows if not r['starts_inside_goal_radius']]),
                target_all=summarize(targets), target_outside=summarize(tout), long=summarize(long),
                short_mid=summarize([r for r in rows if r['start_goal_distance'] < 100]))
    for row in rows:
        for key in LEGACY_PLACEHOLDERS:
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
            data['readout'] = score_readout(agent, read, records, path)
            assert data['readout']['frames'] == data['all_agents']['frames']
            path.replace(frames)
        if reference:
            path = Path(tmp) / sample.name
            data['reference'] = save_reference(records, path, int(group[1]), step)
            path.replace(sample)
    data['elapsed_seconds'] = monotonic() - start
    atomic_write_json(dest, data)
    print(f"{cohort} {group} {step} safe {data['all_agents']['n_safe_success']}/{len(rows)}, "
          f"long {data['long']['n_safe_success']}/{len(long)}, outside {data['target_outside']['n_safe_success']}/{len(tout)}",
          flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--group', choices=GROUPS, required=True)
    cli.add_argument('--step', type=int, choices=STEPS, required=True)
    cli.add_argument('--cohort', choices=('all', *N_CARS), default='all')
    args = cli.parse_args()
    cohorts = list(N_CARS) if args.step == 300000 else ['fixed']
    for cohort in cohorts if args.cohort == 'all' else [args.cohort]:
        marker=folder(args.group,args.step,cohort)/'default_actor.json'
        existed=marker.is_file()
        run(args.group, args.step, cohort)
        if not existed:
            with (ROOT/'logs/analysis.log').open('a') as out:
                subprocess.Popen(['./cpu.sh','post.py',str(args.step) if cohort=='fixed' else cohort],
                                 cwd=ROOT,stdout=out,stderr=subprocess.STDOUT)
