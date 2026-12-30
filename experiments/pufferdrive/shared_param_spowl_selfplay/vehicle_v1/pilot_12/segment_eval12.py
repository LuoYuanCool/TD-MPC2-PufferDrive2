"""Frozen paired verification, no tuning. Same manifests and batch size as hold10."""
import csv
import sys
from segment12 import s, P10, OUT

seed=int(sys.argv[1])
folder=OUT/str(seed)
for split in ('holdout','replication'):
    src=P10/split
    manifest=src/'ids.csv'
    assert s.digest(manifest)==s.load(src/f'I{seed}.json')['manifest']
    with manifest.open() as f:
        s.test={int(r['map_id']):r for r in csv.DictReader(f)}
    ids=list(s.test)
    assert len(ids)=={'holdout':2048,'replication':3072}[split]
    for arm in ('mean','top','axis'):
        path=folder/f'{arm}_{split}.csv'
        if path.exists(): continue
        checkpoint=folder/f'{arm}.pt'
        ck=s.get(checkpoint)
        assert ck['source']==f'I{seed}' and ck['update_steps']==256
        assert set(ck['train'])<=s.trainids
        records=[]
        for j in range(0,len(ids),48):
            part=ids[j:j+48]
            y,end=s.drive(part,ck['head'],'test')
            records.extend(dict(**s.test[i],outcome=int(u),steps=int(k)) for i,u,k in zip(part,y,end))
        counts=s.classifier([x['outcome'] for x in records])
        s.table(path,records)
        s.dump(path.with_suffix('.json'),dict(seed=seed,arm=arm,manifest=s.digest(manifest),
            checkpoint=s.digest(checkpoint),counts=counts))
        print(seed,arm,split,counts)
