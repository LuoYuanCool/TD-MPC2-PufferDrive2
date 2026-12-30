"""Pilot14-P0: deterministic WOMD replay of individual Actor snapshots."""
import argparse
import csv
import os
from pathlib import Path
from time import monotonic

import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=['C300', 'D300'])
    p.add_argument('--groups', nargs='+', default='A B C1 C2 D E M F'.split())
    p.add_argument('--reps', nargs='+', type=int, default=range(4))
    p.add_argument('--steps', nargs='+', type=int, default=[1, 32])
    p.add_argument('--smoke', action='store_true', help='first original batch only')
    p.add_argument('--holdout', action='store_true')
    args = p.parse_args()
    os.environ['P11_WOMD'] = '1'
    from eval11 import scenarios, rollout, save
    from model13 import ROOT, load_model, model11
    from summary11 import identity
    model11.env._private_bridge.__globals__['BUILD'] = Path(__file__).resolve().parent / 'cache'
    base = ROOT / ('runs/s1/C' if args.model == 'C300' else '../pilot_12/runs/s1/D')
    ag, ck = load_model(base / 'checkpoints/step-00300000.pt')
    assert not ag.model.training and not ck['spec']['gru'] and ck['group'] == args.model[0]
    source = (Path(__file__).resolve().parent/'out') / args.model
    dest = source / ('holdout' if args.holdout else 'dev')
    if args.smoke:
        dest = dest / 'smoke'
    dest.mkdir(parents=True, exist_ok=True)
    directory, rows = scenarios('dev')
    if args.holdout:
        from calibrate import held_out
        rows = held_out(ROOT, rows)
    else:
        with (base / 'eval/300000/dev.csv').open() as f:
            ref = list(csv.DictReader(f))
    if args.smoke:
        rows = rows[:48]
    targets = (['A'] if 'A' in args.groups else []) + [
        f'{rep}_{arm}_{step}' for rep in args.reps for step in args.steps
        for arm in args.groups if arm != 'A']
    for key in targets:
        start = monotonic()
        if key != 'A':
            state = torch.load((source/'smoke' if args.smoke else source) / f'{key}.pt', weights_only=True, map_location='cpu')
            ag.model._pi.load_state_dict(state)
        records = []
        for i in range(0, len(rows), 48):
            records.extend(rollout(ag, False, directory, rows[i:i+48], False))
        assert list(map(identity, records)) == list(map(identity, rows))
        if key == 'A' and not args.holdout:
            for r, old in zip(records, ref):
                assert identity(r) == identity(old)
                assert (r['outcome'], r['steps']) == (int(old['outcome']), int(old['steps'])), (r, old)
        save(dest / f'{key}.csv', records)
        print(f'{key} {len(rows)} maps in {monotonic() - start:.3f}s', flush=True)


if __name__ == '__main__':
    main()
