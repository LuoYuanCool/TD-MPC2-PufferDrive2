"""Pilot13 uses the same deterministic rollout and split definitions as Pilot12."""
import argparse
import os
from pathlib import Path
from time import monotonic

import numpy as np
from eval11 import rollout, save, scenarios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('split', choices=('dev', 'test', 'replication', 'self'))
    parser.add_argument('--limit', type=int, help='smoke check only, no files written')
    args = parser.parse_args()
    start = monotonic()
    selfplay = args.split == 'self'
    os.environ['P11_WOMD'] = '0' if selfplay else '1'
    ck = args.checkpoint.absolute()
    from model13 import load_model
    agent, saved = load_model(ck)
    directory, cases = scenarios(args.split)
    if args.limit is not None:
        assert args.limit > 0
        cases = [r for r in cases if float(r['initial_distance']) >= 2.][:args.limit]
    batch = 16 if selfplay else 48
    rows = []
    for i in range(0, len(cases), batch):
        rows.extend(rollout(agent, False, directory, cases[i:i+batch], selfplay))
    if args.limit is not None:
        print('Smoke only, safe / collision / offroad / timeout',
              np.bincount([r['outcome'] for r in rows], minlength=4).tolist())
        return
    # A historical D checkpoint must never write results under Pilot12.
    out = Path(__file__).resolve().parent/'runs/s1'/saved['group']/'eval'/str(saved['gradient_updates'])
    out.mkdir(parents=True, exist_ok=True)
    if selfplay:
        assert len(rows) == 4511
        save(out/'self_all.csv', rows)
        rows = [r for r in rows if r['is_sdc'] and r['initial_distance'] >= 2.]
        assert len(rows) == 736
    save(out/f'{args.split}.csv', rows)
    print(f'Evaluation {monotonic()-start:.2f} s')


if __name__ == '__main__':
    main()
