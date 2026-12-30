"""One shuffle on the eligible training roster. External manifests for exclusion only."""
import csv
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
v=root.parent
def read(path):
    with (v/path).open() as f:return list(csv.DictReader(f))
exclude={r['scenario_id'] for p in ('fixed','fresh','independent') for r in read(f'manifests/{p}.csv')}
for p in ('replication','holdout'):
    exclude.update(r['scenario_id'] for r in read(f'pilot_10_retention/{p}/ids.csv'))
skip={r['scenario_id'] for p in ('pilot_14_p1/out/holdout/D300.csv','pilot_14/out/D300/holdout/A.csv') for r in read(p)}
ids=np.load(v/'pilot_08_avc/data/train.npz')['maps']
train={int(r['map_id']):r for r in read('manifests/train.csv') if r['is_sdc']=='True' and r['starts_inside_goal_radius']=='False'}
assert len(train)==len({r['scenario_id'] for r in train.values()}) and len(set(ids))==7953
assert not (set(ids)&set(np.load(v/'pilot_08_avc/data/dev.npz')['maps']))
assert not ({r['scenario_id'] for r in train.values()}&exclude)
ordered=[train[mid] for mid in np.random.default_rng(15001).permutation(ids) if train[mid]['scenario_id'] not in skip]
print('eligible',len(ordered))
for name,lo,hi in [('train',0,3072),('valid',3072,5120),('blind',5120,7168)]:
    part=ordered[lo:hi]
    assert len(part)==hi-lo
    with (root/'out'/f'{name}.csv').open('w') as f:
        w=csv.DictWriter(f,['map_id','scenario_id','track_id','initial_distance'],extrasaction='ignore')
        w.writeheader()
        w.writerows(part)
    print(name,len(part))
