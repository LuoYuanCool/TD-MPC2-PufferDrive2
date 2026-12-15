"""C_v11 deterministic first-life fleet evaluations and held-out readout diagnostics."""
import argparse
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

GROUPS = ('shared', *'RDABC')
STEPS = tuple(range(250000, 300001, 5000))


def checkpoint_path(group, step):
    if group not in GROUPS or step not in STEPS or (group == 'shared') != (step == 250000):
        raise ValueError(f'Invalid group or clock {group}@{step}')
    if group == 'shared':
        return ROOT.parent / 'C_v10/shared/checkpoints/resume_250k.pt'
    return ROOT / group / 'checkpoints' / f'step-{step:08d}.pt'


def load_agent(group, step, diagnostic):
    from cv11_model import create_agent
    checkpoint = checkpoint_path(group, step)
    saved = torch.load(checkpoint, mmap=True, map_location='cpu', weights_only=False)
    version = 'C_v10' if group == 'shared' else 'C_v11'
    if (saved['experiment'], saved['group'], saved['gradient_updates']) != (version, group, step):
        raise ValueError(f'Incorrect experiment, branch or clock in {checkpoint}')
    agent, cfg, _ = create_agent(saved['native_layout'], 'R' if group == 'shared' else group,
                                 seed=EVAL_SEED, compile_flag=False)
    agent.load(saved)
    agent.scale.load_state_dict(saved['scale'])
    agent.model.eval()
    assert agent.factor and agent.constrain_p and agent.mode == 'fixed_length'
    read = None
    if diagnostic:
        sys.path.insert(0, str(ROOT))
        from readout import load_for_eval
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
    """Keep the exact C_v9 rollout, retaining each realized process reward for diagnostics."""
    record = _base_frames(row, trace, obs, dt)
    reward = trace[:, FRAME_FIELDS.index('ddr_v4_global')].copy()
    # DDR goal is paid only on reaching, which closes the first life immediately.
    if not record['reached'][-1] and row['component_goal'] != 0:
        raise ValueError('Unaligned goal reward')
    reward[-1] -= row['component_goal']
    record['drive_true'] = reward
    return record


@torch.inference_mode()
def score_readout(agent, read, records, path):
    """Read-only scoring after closure, all real first-life transitions including post-incident."""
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
    if not np.isfinite(y).all() or not np.allclose(y[:, 1:].sum(1), 1., atol=1e-6, rtol=0):
        raise FloatingPointError('Nonfinite prediction or malformed joint events')

    def event_stats(prob, truth):
        return dict(pred=float(prob.mean()), true=float(truth.mean()),
                    brier=float(np.square(prob - truth).mean()))

    np.savez_compressed(path, **x, drive_pred=y[:, 0], joint_probs=y[:, 1:], joint_class=classes)
    y = y.astype(np.float64)
    return dict(frames=len(obs), drive_mae=float(np.abs(y[:, 0] - x['drive_true']).mean()),
                drive_pred=float(y[:, 0].mean()), drive_true=float(x['drive_true'].mean(dtype=np.float64)),
                incident=event_stats(y[:, 3] + y[:, 4], classes >= 2),
                safe_goal=event_stats(y[:, 2], classes == 1),
                weighting='all first-life decision frames equally, including post-incident',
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
    diagnostic = group in ('A', 'B', 'C', 'D') and cohort != 'fixed'
    frames = out / 'readout_frames.npz'
    identity = dict(experiment='C_v11', architecture='V9-D', group=group, step=step, cohort=cohort,
                    checkpoint=str(checkpoint), background_checkpoint=str(checkpoint), mode='default_actor',
                    map_ids=maps, evaluation_seed=EVAL_SEED, map_manifest=str(path))
    if dest.exists():
        prior = json.loads(dest.read_text())
        if any(prior[k] != v for k, v in identity.items()):
            raise ValueError(f'Previous evaluation differs at {dest}')
        if all_csv.exists() and targets_csv.exists() and (not diagnostic or ('readout' in prior and frames.exists())):
            return
    precision = setup(f'C_v11/eval/{cohort}/{group}/{step}')
    agent, cfg, read = load_agent(group, step, diagnostic)
    with patch.object(fleet, 'frame_data', readout_frames if diagnostic else _base_frames):
        dt, rows, records = fleet._rollout(agent, cfg, maps, expected, diagnostic)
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
        run(args.group, args.step, cohort)
