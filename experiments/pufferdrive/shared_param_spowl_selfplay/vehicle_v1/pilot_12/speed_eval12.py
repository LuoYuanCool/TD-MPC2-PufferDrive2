"""WOMD sensitivity to the recorded first-frame speed only. No changes to any native library."""
import csv
import sys
import numpy as np
from speed12 import DEST,s,P10,parse,replay


def run(seed):
    w=s.get(P10/f'I{seed}/actor.pt')['head']
    for split in ('test','replication','holdout'):
        path=DEST/f'I{seed}_{split}.csv'
        assert not path.exists()
        source=P10/f'I{seed}/test.csv' if split=='test' else P10/split/f'I{seed}.csv'
        with source.open() as f:ref=list(csv.DictReader(f))
        if split!='test':
            with (P10/split/'ids.csv').open() as f:s.test={int(r['map_id']):r for r in csv.DictReader(f)}
        ids=[int(r['map_id']) for r in ref]
        assert set(ids)==set(s.test) and len(ids)==len(s.test)
        rows=[]
        for j in range(0,len(ids),48):
            part=ids[j:j+48]
            raw=[parse(s.VROOT,i) for i in part]
            y,t,count,first=replay(part,w,'test',raw,'first')
            for k,r in enumerate(ref[j:j+len(part)]):
                assert raw[k][0]==r['scenario_id'] and r['track_id']==s.test[part[k]]['track_id']
                rows.append(dict(map_id=part[k],scenario_id=r['scenario_id'],track_id=r['track_id'],
                                 initial=count[k,3],moving_initial=count[k,4],first_comparable=count[k,5],first_forward=count[k,6],
                                 native=int(r['outcome']),native_end=int(r['steps']),first=y[k],first_end=t[k]))
        s.table(path,rows)
        print(seed,split,len(rows),s.classifier([r['native'] for r in rows]),s.classifier([r['first'] for r in rows]))


if __name__=='__main__':
    run(int(sys.argv[1]))
