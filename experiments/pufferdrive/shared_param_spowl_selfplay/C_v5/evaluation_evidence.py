"""Check saved deployment identities and extract the two historical empirical cost series."""
import csv
import json
from pathlib import Path

from paired_results import ROOT, write_rows

HIST = ROOT.parent / 'C_v4'
MILESTONES = (50_000, 100_000, 150_000, 200_000, 250_000, 300_000)
HIST_MODES = ('default_actor', 'target_default', 'target_reward_mppi', 'target_safe_mppi', 'target_ppo', 'all_ppo')
BEST_MODES = ('target_default', 'target_efficiency', 'target_conservative', 'target_reward_mppi', 'target_safe_mppi', 'target_ppo')
DATA = ROOT / 'analysis' / 'run_identity'


def historical_costs():
    data = []
    with (HIST / 'logs/training.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            if row['gradient_updates'] >= 100_000:
                data.append(dict(updates=row['gradient_updates'], dynamic_c_emp=row['empirical']['c_emp'],
                                 pid_anchor_in_metrics=row['metrics']['empirical_cost'],
                                 cost_batch=row['metrics']['cost_batch']))
    write_rows(DATA / 'cv4_empirical_cost.csv', data)
    return data


def check_saved(group, output, step, expected_checkpoint, modes, expected_maps, expected_counts, gamma):
    records = []
    for mode in modes:
        folder = output / str(step)
        path = folder / (mode + '.json')
        with path.open() as f:
            row = json.load(f)
        if (row['mode'] != mode or row['step'] != step or row['checkpoint_updates'] != step or
                Path(row['checkpoint']).resolve() != expected_checkpoint.resolve() or row['evaluation_seed'] != 20261119):
            raise ValueError(f'Unexpected checkpoint, step, seed or policy in {path}')
        counts = tuple(row[s]['n_vehicles'] for s in ('all_agents', 'target_all', 'target_outside'))
        if counts != expected_counts:
            raise ValueError(f'Unexpected vehicle denominators {counts} in {path}')
        with (folder / (mode + '_targets.csv')).open(newline='') as f:
            actual_maps = [int(r['map_id']) for r in csv.DictReader(f)]
        if actual_maps != expected_maps or row.get('map_ids', actual_maps) != expected_maps:
            raise ValueError(f'Map identities or order differ in {path}')
        inherited = group == 'historical' and mode == 'default_actor'
        if not inherited and (row['reward_discount'] != gamma or row['cost_discount'] != .997):
            raise ValueError(f'Unexpected effective discount in {path}')
        records.append(dict(group=group, step=step, mode=mode, output=str(path.relative_to(ROOT)),
                            checkpoint=row['checkpoint'], seed=row['evaluation_seed'],
                            reward_discount=row.get('reward_discount'), cost_discount=row.get('cost_discount'),
                            evidence='archived actor evaluation, discount not logged or used for action selection' if inherited else 'logged after actual checkpoint load',
                            all_vehicles=counts[0], targets=counts[1], outside_targets=counts[2]))
    return records


def collect(*, complete):
    DATA.mkdir(parents=True, exist_ok=True)
    costs = historical_costs()
    baseline = ROOT / 'baseline/evaluations'
    native = json.loads((baseline / '200000/target_safe_mppi.json').read_text())
    maps = json.loads(Path(native['map_manifest']).read_text())
    counts = (1802, 256, 224)
    old_weights = HIST / 'checkpoints/step-00200000.pt'
    rows = check_saved('historical', baseline, 200_000, old_weights, HIST_MODES, maps, counts, .95)
    if complete:
        for arm in ('prefix', 'B', 'A', 'C'):
            for step in MILESTONES:
                if (arm == 'prefix' and step > 100_000) or (arm in ('A', 'B') and step <= 100_000):
                    continue
                weights = ROOT / arm / 'checkpoints' / f'step-{step:08d}.pt'
                rows += check_saved(arm, ROOT / arm / 'evaluations', step, weights, ('default_actor',), maps, counts, .99)
        best = json.loads((ROOT / 'reports/best_actor.json').read_text())
        rows += check_saved('best', ROOT / 'best/evaluations', best['step'], Path(best['checkpoint']), BEST_MODES, maps, counts, .99)
        manifest = json.loads((ROOT / 'configs/independent_validation.json').read_text())
        if manifest['available']:
            holdout = ROOT / 'independent'
            # The frozen independent list was also enumerated at native reset.
            hc = (1691, 256, 256)
            rows += check_saved('independent_best', holdout/'best', best['step'], Path(best['checkpoint']), ('default_actor',), manifest['map_ids'], hc, .99)
            rows += check_saved('independent_C_v4', holdout/'C_v4', 200_000, old_weights, ('default_actor','all_ppo'), manifest['map_ids'], hc, .95)
    if len({row['output'] for row in rows}) != len(rows):
        raise ValueError('Two deployments own the same output path')
    write_rows(DATA / 'evaluation_sources.csv', rows)
    return rows, costs


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--complete', action='store_true')
    argv = parser.parse_args()
    saved, costs = collect(complete=argv.complete)
    print(f'{len(saved)} evaluation records, {len(costs)} historical training records')
