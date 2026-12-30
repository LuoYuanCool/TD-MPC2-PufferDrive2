"""All frozen endpoints on both Pilot10 evaluation manifests, CPU-only."""
import csv
import sys
from segment12 import s,P10
from adv12 import DEST


def run(seed,split):
    src=P10/split
    manifest=src/'ids.csv'
    assert s.digest(manifest)==s.load(src/'identity.json')['sha']
    with manifest.open() as f:s.test={int(r['map_id']):r for r in csv.DictReader(f)}
    ids=list(s.test)
    assert len(ids)=={'holdout':2048,'replication':3072}[split]
    for out in (DEST,DEST/'projected'):
        for kind in ('absolute','relative'):
            path=out/f'{kind}_{seed}_{split}.csv'
            if path.exists():continue
            cp=out/f'actor_{kind}_{seed}.pt'
            model=s.get(cp)
            assert model['source']=='350K' and model['seed']==seed and model['updates']==256
            rows=[]
            for j in range(0,len(ids),48):
                part=ids[j:j+48]
                y,t=s.drive(part,model['head'],'test')
                rows.extend(dict(**s.test[i],outcome=int(v),steps=int(k)) for i,v,k in zip(part,y,t))
            counts=s.classifier([r['outcome'] for r in rows])
            s.table(path,rows)
            s.dump(path.with_suffix('.json'),dict(seed=seed,kind=kind,checkpoint=s.digest(cp),manifest=s.digest(manifest),counts=counts))
            print(seed,out.name,kind,split,counts)


if __name__=='__main__':
    for split in ('holdout','replication'):
        run(int(sys.argv[1]),split)
