"""Pilot11 deterministic Actor. Each process uses exactly one native traffic mode."""
import argparse
import csv
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

VEHICLE = Path(__file__).resolve().parents[1]
MAN = VEHICLE / 'manifests'


def scenarios(split):
    if split == 'replication':
        with (VEHICLE / 'pilot_10_retention/replication/ids.csv').open() as f:
            rows = [dict(r, cohort='replication') for r in csv.DictReader(f)]
    else:
        rows = []
        for cohort in (['train'] if split == 'dev' else ['fixed', 'independent', 'fresh']):
            with (MAN / f'{cohort}.csv').open() as f:
                rows.extend(dict(r, cohort=cohort) for r in csv.DictReader(f)
                            if r['is_sdc'] == 'True' and
                            (split == 'self' or r['starts_inside_goal_radius'] == 'False'))
        if split == 'dev':
            # Training maps previously reserved for internal correction monitoring.
            # Read only map IDs, never Pilot08 labels, trajectories or weights.
            train = {int(r['map_id']): r for r in rows}
            with np.load(VEHICLE / 'pilot_08_avc/data/dev.npz') as data:
                rows = [dict(train[int(i)], cohort='dev') for i in data['maps']]
    expected = {'self': 768, 'test': 736, 'replication': 3072, 'dev': 768}
    assert len(rows) == len({r['scenario_id'] for r in rows}) == expected[split]
    index = MAN / ('train.json' if split == 'dev' else 'fixed.json')
    return json.loads(index.read_text())['map_dir'], rows


@torch.inference_mode()
def rollout(agent, gru, map_dir, rows, selfplay):
    from common_sp import EVAL_SEED
    from model11 import History, VehicleEnv
    ids = [int(r['map_id']) for r in rows]
    env = VehicleEnv(map_dir, len(ids), EVAL_SEED, 1, map_ids=ids,
                     evaluation=True, condition_mode='default', route='Global')
    try:
        for i, r in enumerate(rows):
            scene = env.identity(i)
            assert scene['target_is_sdc'] and (scene['map_id'], scene['scenario_id'],
                    scene['target_track_id']) == (ids[i], r['scenario_id'], int(r['track_id']))
        active = env.active_mask.astype(bool)
        if not selfplay:
            assert np.all(env.active_counts == 1)
        # Native observation stores ego-frame goal xy with a common positive scale.
        xy = env.obs_all[..., :2].astype(np.float64)
        bearing = np.degrees(np.arctan2(xy[..., 1], xy[..., 0]))
        outcome = np.full(active.shape, -1, np.int8)
        length = np.zeros(active.shape, np.int32)
        sat = np.zeros((*active.shape, 2), np.int32)
        history = History(env) if gru else None
        for _ in range(env.max_steps):
            live = active & (outcome == -1)
            lanes = live.any(axis=1)
            if not lanes.any():
                break
            # Already scored traffic still drives and reacts to unfinished peers.
            acted = active & lanes[:, None]
            obs = history.pack(env) if gru else env.actor_observations()
            x = torch.as_tensor(obs[acted], device=agent.device)
            z = agent.model.encode(x, None)
            a = np.zeros((*active.shape, 2), np.float32)
            a[acted] = agent.model._pi(z).chunk(2, -1)[0].tanh().cpu().numpy()
            if not np.isfinite(a).all():
                raise ValueError('Non-finite Actor output')
            step = env.step_all_agents(a, lanes)
            if gru:
                history.advance(a, step)
            length[live] += 1
            sat[live] += np.abs(a[live]) > .95
            hit = step['events']
            done = live & ((hit > 0) | step['terminated'] | step['truncated'])
            # First collision/off-road takes precedence over same-tick arrival.
            outcome[done] = np.where(hit[done] > 0, hit[done], np.where(step['reached'][done], 0, 3))
        assert (outcome[active] >= 0).all()
        results = []
        for i, s in zip(*np.nonzero(active)):
            results.append(dict(map_id=ids[i], scenario_id=rows[i]['scenario_id'],
                track_id=int(env.track_ids[i, s]), cohort=rows[i]['cohort'],
                bearing_deg=bearing[i, s], initial_distance=float(env.init_distances[i, s]),
                outcome=int(outcome[i, s]), steps=int(length[i, s]), is_sdc=int(s == env.targets[i]),
                sat_accel=int(sat[i, s, 0]), sat_steer=int(sat[i, s, 1])))
        return results
    finally:
        env.close()


def save(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)
    print(path, 'safe / collision / off-road / timeout',
          np.bincount([r['outcome'] for r in rows], minlength=4).tolist(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('split', choices=('dev', 'self', 'test', 'replication'))
    parser.add_argument('--limit', type=int, help='short smoke run only')
    args = parser.parse_args()
    args.checkpoint = args.checkpoint.absolute()
    start = monotonic()
    selfplay = args.split == 'self'
    if not selfplay:
        os.environ['P11_WOMD'] = '1'
    from model11 import load_model
    agent, saved = load_model(args.checkpoint)
    out = args.checkpoint.parents[1] / 'eval' / str(saved['gradient_updates'])
    out.mkdir(parents=True, exist_ok=True)
    map_dir, cases = scenarios(args.split)
    if args.limit is not None:
        # In a short test use identical SDC identities in both traffic modes.
        cases = [r for r in cases if float(r['initial_distance']) >= 2.][:args.limit]
    batch = 16 if selfplay else 48
    results = []
    for i in range(0, len(cases), batch):
        results.extend(rollout(agent, saved['spec']['gru'], map_dir, cases[i:i+batch], selfplay))
    if selfplay:
        if args.limit is None:
            assert len(results) == 4511
        save(out / 'self_all.csv', results)
        results = [r for r in results if r['is_sdc'] and r['initial_distance'] >= 2.]
        if args.limit is None:
            assert len(results) == 736
    save(out / f'{args.split}.csv', results)
    print(f'Evaluation {monotonic()-start:.2f} s')


if __name__ == '__main__':
    main()
