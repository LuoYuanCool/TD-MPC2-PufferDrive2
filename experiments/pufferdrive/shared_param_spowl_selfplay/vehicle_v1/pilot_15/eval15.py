"""Autonomous SDC evaluation. Start a fresh process for each traffic mode."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rollout(ag, rows, directory, selfplay):
    # eval11's first-event rule. Continue driving all peers on unfinished SDC
    # maps, including peers whose own first event has already been scored.
    from frozen import environment, policy
    e = environment(rows, directory)
    try:
        n = len(rows)
        k = np.arange(n), e.targets.astype(int)
        active = e.active_mask.astype(bool)
        assert active[k].all() and (selfplay or (active.sum(1) == 1).all())
        distance = e.init_distances[k].astype(float)
        np.testing.assert_allclose(distance, [float(r['initial_distance']) for r in rows], atol=1e-4, rtol=0)
        xy = e.obs_all[k][:, :2].astype(float)
        bearing = np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))
        y = np.full(n, -1, int)
        steps = np.zeros(n, int)
        sat = np.zeros((n, 2), int)
        for t in range(e.max_steps):
            live = y < 0
            if not live.any():
                break
            acted = active & live[:, None]
            x = e.actor_observations()[acted]
            xp = np.pad(x, ((0, -len(x) % 256), (0, 0)))
            a = np.zeros((*active.shape, 2), np.float32)
            a[acted] = policy(ag, xp)[:len(x)]
            if not np.isfinite(a).all():
                raise ValueError('Nonfinite policy output')
            sat += np.abs(a[k]) > .95
            o = e.step_all_agents(a, live)
            hit = o['events'][k]
            done = live & ((hit > 0) | o['terminated'][k] | o['truncated'][k])
            y[done] = np.where(hit > 0, hit, np.where(o['reached'][k], 0, 3))[done]
            steps[done] = t + 1
        assert np.isin(y, [0, 1, 2, 3]).all()
        return [dict(map_id=r['map_id'], scenario_id=r['scenario_id'], track_id=r['track_id'],
                     initial_distance=distance[i], bearing_deg=bearing[i], outcome=y[i],
                     steps=steps[i], agents=active[i].sum(), sat_accel=sat[i, 0], sat_steer=sat[i, 1])
                for i, r in enumerate(rows)]
    finally:
        e.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('split', choices=['smoke', 'valid', 'blind'])
    p.add_argument('traffic', choices=['womd', 'self'])
    p.add_argument('models', nargs='+', choices=['I909', 'I910', 'I911', 'P350', 'D300', 'C275', 'C300'])
    p.add_argument('--arms', default='A', help='I models only, e.g. ABCDE')
    p.add_argument('--batch', type=int)
    args = p.parse_args()
    selfplay = args.traffic == 'self'
    assert not (selfplay and args.split == 'blind')
    os.environ['P11_WOMD'] = '0' if selfplay else '1'
    import torch
    from frozen import V, I, CT, DT, P350, get_model, model11
    from eval11 import rollout as original
    model11.env._private_bridge.__globals__['BUILD'] = ROOT / 'cache'
    directory = json.loads((V / 'manifests/train.json').read_text())['map_dir']
    smoke = args.split == 'smoke'
    manifest = OUT / ('train.csv' if smoke else args.split + '.csv')
    with manifest.open() as f:
        rows = [dict(r, cohort=args.split) for r in csv.DictReader(f)]
    if smoke:
        rows = rows[:32]
    assert len(rows) == len({int(r['map_id']) for r in rows}) == len({r['scenario_id'] for r in rows})
    assert len(rows) == (32 if smoke else 2048)
    folder = OUT / ('eval_' + args.split) / args.traffic
    folder.mkdir(parents=True, exist_ok=True)
    batch = args.batch or (96 if selfplay else 256)
    for name in args.models:
        ag = get_model(name)
        if name == 'P350':
            # Override the historical CPU compatibility flag for the common Pilot15 protocol.
            ag.device = torch.device('cuda')
            ag.model._encoder.cuda()
            ag.model._pi.cuda()
        assert torch.device(ag.device).type == 'cuda' and not torch.backends.cuda.matmul.allow_tf32
        is_i = name.startswith('I')
        base = (I / name / 'actor.pt' if is_i else P350 if name == 'P350' else
                (CT if name.startswith('C') else DT) / f'checkpoints/step-{int(name[1:])*1000:08d}.pt')
        for arm in (args.arms if is_i else ['']):
            path = base
            if is_i:
                path = base if arm == 'A' else OUT / name / (arm + '.pt')
                state = torch.load(path, map_location='cpu', weights_only=True)
                assert state['step'] == (2560 if arm == 'A' else 2816)
                assert state['seed'] == int(name[1:]) and state['parent_id'] == digest(P350)
                ag.model._pi.load_state_dict({k[4:]: v for k, v in state['head'].items()})
            stem = f'{name}_{arm}' if is_i else name
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            data = []
            for j in range(0, len(rows), batch):
                data.extend(rollout(ag, rows[j:j+batch], directory, selfplay))
            elapsed = perf_counter() - start
            peak = torch.cuda.max_memory_allocated()
            if smoke:
                old = [r for r in original(ag, False, directory, rows, selfplay) if r['is_sdc']]
                for u, v in zip(data, old, strict=True):
                    assert all(str(u[k]) == str(v[k]) for k in ('map_id', 'scenario_id', 'track_id', 'outcome', 'steps')), (u, v)
            meta = dict(split=args.split, traffic=args.traffic, model=stem, maps=len(rows), batch=batch,
                        outcomes=np.bincount([r['outcome'] for r in data], minlength=4).tolist(),
                        steps=int(sum(r['steps'] for r in data)),
                        agent_steps=int(sum(r['steps'] * r['agents'] for r in data)),
                        seconds=elapsed, peak_allocated_bytes=peak, checkpoint_sha256=digest(path),
                        manifest_sha256=digest(manifest), device='cuda', precision='fp32', padding=256)
            with (folder / (stem + '.csv')).open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
            (folder / (stem + '.json')).write_text(json.dumps(meta, indent=2))
            print(meta, flush=True)
        del ag


if __name__ == '__main__':
    main()
