"""Replicate the complete factorial design after a usable first round, independent of effect sign."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, stdev
import subprocess

from summary11 import read, write

RUNS = Path(__file__).resolve().parent/'runs'


def results(seed):
    base = RUNS/f's{seed}'
    for group in 'ABCD':
        done = json.loads((base/group/'logs/complete.json').read_text())
        assert done['gradient_updates'] == done['training_world_steps'] == 300000
        risk = done['first_risk']
        if not risk or risk['step'] <= 100000 or risk['applied'] <= 0:
            raise RuntimeError(f'Check safety schedule before repeating seed {seed}, group {group}: {risk}')
    costs = read(base/'training_cost.csv')
    assert {row['group'] for row in costs} == set('ABCD')
    scores = {(r['split'],r['subset'],r['group']): float(r['safe_pct'])
              for r in read(base/'summary.csv') if r['step']=='300000' and r['source']=='pilot11'}
    effects = {(r['split'],r['subset'],r['comparison']): float(r['delta_pp'])
               for r in read(base/'effects.csv')}
    for split in ('self','self_all','test','replication'):
        rates = {g:scores[split,'all',g] for g in 'ABCD'}
        print('Seed', seed, split, 'safe %', rates, 'interaction pp', effects[split,'all','D-B-C+A'])
    return scores, effects


def main():
    # Wait on the same lock as batch11.sh. No extra training or GPU allocation while waiting.
    subprocess.run(['flock',str(RUNS/'pilot11.lock'),'true'],check=True)
    scores, effects = defaultdict(list), defaultdict(list)
    for seed in (1,2,3):
        if seed > 1:
            with (RUNS/f's{seed}.log').open('a') as log:
                subprocess.run(['bash','batch11.sh',str(seed)],stdout=log,stderr=subprocess.STDOUT,check=True)
        values, contrasts = results(seed)
        for source, dest in [(values,scores),(contrasts,effects)]:
            for key, value in source.items():
                dest[key].append(value)
    for name, data in [('safe_pct',scores),('effect_pp',effects)]:
        rows = []
        for (split, subset, label), v in data.items():
            assert len(v) == 3
            rows.append(dict(split=split, subset=subset, label=label, s1=v[0], s2=v[1], s3=v[2],
                             mean=mean(v), sample_sd=stdev(v)))
        write(RUNS/f'paired_{name}.csv', rows)


if __name__ == '__main__':
    main()
