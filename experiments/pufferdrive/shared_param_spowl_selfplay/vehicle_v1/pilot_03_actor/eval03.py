"""Evaluate one pilot 03 checkpoint in a fresh process with the default Actor."""
import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

import eval02 as prior
from common_sp import EVAL_SEED, atomic_write_json, enforce_strict_fp32
from C_v11.readout import load_for_eval
from pilot_model import create_agent


ROOT = Path(__file__).resolve().parent
EXPERIMENT = 'vehicle_v1/pilot_03_actor'
GROUPS = ('R0', 'R1')
STEPS = (315000, 320000, 325000, 330000)
OUTPUTS = ('vehicles.csv', 'latency.csv', 'actions.npy', 'frames.npz')


def checkpoint(group, step):
    if group not in GROUPS or step not in STEPS:
        raise ValueError(f'Unknown pilot 03 checkpoint {group}@{step}')
    return ROOT / group / 'checkpoints' / f'step-{step:08d}.pt'


def load_agent(group, step):
    path = checkpoint(group, step)
    saved = torch.load(path, weights_only=False, mmap=True, map_location='cpu')
    spec = saved['spec']
    if (saved['experiment'], saved['group'], saved['route'], spec['seed'], spec['method']) != (
            EXPERIMENT, group, 'Global', 1, 'D'):
        raise ValueError(f'Incorrect experiment, group, route, seed or method in {path}')
    counts = dict(gradient_updates=saved['gradient_updates'], readout_updates=saved['readout']['updates'])
    if not (counts['gradient_updates'] == counts['readout_updates'] == saved['readout_updates'] == step):
        raise ValueError(f'Inconsistent update counts in {path}: {counts}')
    agent, cfg, _ = create_agent(saved['native_layout'], 'D', seed=1, compile_flag=False)
    agent.cfg = cfg = replace(cfg, work_dir=str(ROOT), drive_output=str(ROOT))
    agent.load(saved)
    agent.scale.load_state_dict(saved['scale'])
    agent.model.eval()
    counts['actor_updates'] = int(agent.model.actor_update_count)
    if counts['actor_updates'] != step:
        raise ValueError(f'Incorrect Actor update count in {path}: {counts}')
    assert agent.branch == 'I' and agent.factor and agent.constrain_p and agent.mode == 'fixed_length'
    assert np.isclose(float(agent.discount), .95) and np.isclose(float(agent.cost_discount), .997)
    assert agent.scale.value.item() > 0
    # Require a loadable readout even though the deterministic policy never queries it.
    load_for_eval(saved['readout'], agent.device)
    return agent, cfg, counts


def files():
    hashes = prior.files()
    extra = (ROOT / 'eval03.py', ROOT / 'local03.py', ROOT / 'run.sh',
             prior.SELFPLAY / 'common_sp.py', prior.SELFPLAY / 'C_v4/model.py',
             prior.SELFPLAY / 'C_v12/cv12_model.py',
             prior.SELFPLAY.parents[2] / 'tdmpc2/envs/ddr_v1.json')
    hashes.update({str(p): prior.digest(p) for p in extra})
    return hashes


def publish(out, manifest, data, rows, frames, actions, times, start):
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix='A_all.tmp-') as temp:
        stage = Path(temp)
        np.save(stage / 'actions.npy', actions)
        np.savez_compressed(stage / 'frames.npz', **frames)
        for name, records in (('vehicles', rows), ('latency', times)):
            with (stage / f'{name}.csv').open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
        prior.check_csv(stage / 'vehicles.csv', manifest)
        data['checks'] = {k: prior.digest(stage / k) for k in OUTPUTS}
        data['seconds'] = perf_counter() - start
        atomic_write_json(stage / 'summary.json', data)
        stage.rename(out)


def run(group, step, cohort='fixed', mode='A', scope='all'):
    ckpt = checkpoint(group, step)
    if (mode, scope) != ('A', 'all') or cohort not in prior.orig.COHORTS or (
            step != STEPS[-1] and cohort != 'fixed'):
        raise ValueError(f'Outside pilot 03 evaluation plan: {group}@{step} {cohort} {mode}_{scope}')
    path = ROOT.parent / 'manifests' / f'{cohort}.json'
    manifest = json.loads(path.read_text())
    identity = dict(experiment=EXPERIMENT, group=group, step=step, cohort=cohort,
                    checkpoint=str(ckpt), weight_hash=prior.digest(ckpt),
                    manifest_hash=prior.digest(path), code=files(), seed=1, eval_seed=EVAL_SEED,
                    mode=mode, scope=scope, background='same rule', planning=False,
                    route='Global', preference='default', torch=str(torch.__version__),
                    gpu=torch.cuda.get_device_name(0))
    out = ROOT / 'eval' / group / str(step) / cohort / 'A_all'
    if out.exists():
        data = json.loads((out / 'summary.json').read_text())
        if data['identity'] != identity or any(data[k] != step for k in (
                'gradient_updates', 'actor_updates', 'readout_updates')):
            raise RuntimeError(f'Incompatible evaluation cache {out}')
        if data['checks'] != {k: prior.digest(out / k) for k in OUTPUTS}:
            raise RuntimeError(f'Corrupt evaluation cache {out}')
        prior.check_csv(out / 'vehicles.csv', manifest)
        print('verified', out)
        return

    start = perf_counter()
    precision = enforce_strict_fp32(EVAL_SEED, label='/'.join(out.parts[-4:]))
    torch.cuda.reset_peak_memory_stats()
    agent, cfg, counts = load_agent(group, step)
    scale = float(agent.scale.value.item())
    assert Path(cfg.drive_validation_dir).resolve() == Path(manifest['map_dir']).resolve()
    maps = manifest['map_ids']
    expected = {r['map_id']: r for r in manifest['scenes']}
    assert len(maps) == len(set(maps)) == len(expected) == 256
    rows, frames, actions, plan, times, diag = prior.rollout(
        cfg.drive_validation_dir, maps, cfg.drive_workers, agent, expected,
        planner=None, cohort=cohort, mode='A', scope='all', geometry=False)
    assert not plan and all(t['n'] == 0 for t in times)
    assert scale == float(agent.scale.value.item())
    populations = dict(all_agents=rows, long=[r for r in rows if r['start_goal_distance'] >= 100],
                       target=[r for r in rows if r['is_target']],
                       outside_target=[r for r in rows if r['is_target'] and not r['starts_inside_goal_radius']])
    data = dict(identity=identity, precision=precision, scale=scale, geometry=diag, planner={},
                gpu_peak_mb=torch.cuda.max_memory_allocated() / 2**20, **counts,
                summaries={k: prior.orig.summarize(v) for k, v in populations.items()})
    for row in rows:
        for key in prior.fleet.LEGACY_PLACEHOLDERS:
            row.pop(key, None)
    publish(out, manifest, data, rows, frames, actions, times, start)
    print(out, round(data['seconds'], 1), data['summaries']['all_agents']['n_safe_success'], len(rows))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--group', choices=GROUPS, required=True)
    cli.add_argument('--step', type=int, choices=STEPS, required=True)
    cli.add_argument('--cohort', choices=prior.orig.COHORTS, default='fixed')
    cli.add_argument('--mode', choices=['A'], default='A')
    cli.add_argument('--scope', choices=['all'], default='all')
    run(**vars(cli.parse_args()))
