"""Select from documented, paired development results, never from BehaviorBench scores."""
import numpy as np, os, json, csv, re
from pathlib import Path
from collections import Counter
V=Path(os.environ['V']); B=Path(os.environ['B'])
H=Path(os.environ['A']).parent/'pilot_33_compare'
rows=list(csv.DictReader((H/'history/paired_history.csv').open(encoding='utf-8-sig')))
ids=[(int(r['map_id']),int(r['track_id']),int(r['sdc'])) for r in rows]
assert len(set(ids))==len(ids)==4861 and len(set(r['scenario_id'] for r in rows))==768
known={};src={}
def add(a,k,x,where):
    tag=(a.replace('31D','31') if a!='31B' else a,int(k))
    assert len(x)==4861 and np.isin(x,range(4)).all()
    if tag in known:assert np.array_equal(x,known[tag]),tag
    known[tag]=np.asarray(x,dtype=np.int8)
    src.setdefault(tag,[]).append(where)
for n in rows[0]:
    m=re.fullmatch(r'(29|30|31D|31B)_(\d+)',n)
    if m:add(m[1],m[2],[int(r[n]) for r in rows],'history/paired_history.csv')
with np.load(H/'panel.npz') as panel:
    assert np.array_equal(panel['ids'],np.asarray(ids))
    for n in panel.files:
        m=re.fullmatch(r'(29|31|32)_(\d+)',n)
        if m:add(m[1],m[2],panel[n],'panel.npz')
for n in ['31','31B','32','33']:
    p=V/('pilot_'+n[:2])/'job/eval_all'
    if n.startswith('31'):p=p/('D' if n=='31' else 'B')
    for file in p.glob('[0-9]*.csv'):
        if not file.stem.isdigit():continue
        d=list(csv.DictReader(file.open(encoding='utf-8-sig')))
        if not d or 'sdc' not in d[0]:continue
        assert len(d)==4861
        y={(int(r['map_id']),int(r['track_id']),int(r['sdc'])):int(r['y']) for r in d}
        add(n,file.stem,[y[i] for i in ids],str(file.relative_to(V)))
rank=[]
for (arm,k),v in known.items():
    a,b,c,d=np.bincount(v,minlength=4)
    rank.append(dict(pilot='31D' if arm=='31' else arm,k=k,success=int(a),n=len(v),rate=float(a/len(v)),collision=int(b),offroad=int(c),timeout=int(d),source='|'.join(src[arm,k])))
rank.sort(key=lambda r:(-r['success'],r['k']))
assert rank[0]['pilot']=='29' and rank[0]['k']==130000
with (B/'selection.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rank[0]);w.writeheader();w.writerows(rank)
for a in sorted(set(r['pilot'] for r in rank)):
    cand=[x for x in rank if x['pilot']==a]
    print(a,len(cand),cand[0]['k'],cand[0]['success'],round(cand[0]['rate']*100,3))
print('total',len(rank))
