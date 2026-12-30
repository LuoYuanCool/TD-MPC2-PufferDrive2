"""Read-only comparison of scored outcomes. No training imports, models, simulator or replay."""
from pathlib import Path
from hashlib import sha256
import csv,json,re
import numpy as np
H=Path('/mnt/data16T/liangshuang-pufferdrive/shared_param_spowl_selfplay/pilot_33_compare')
D=Path('job/diagnosis')
ID=['map_id','scenario_id','track_id','sdc']
def table(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def key(r):return int(r['map_id']),int(r['track_id']),int(r['sdc'])
def build():
    data={}; provenance={}; ref=table(H/'history/paired_history.csv')
    ids=[key(r) for r in ref]
    sid={key(r):r['scenario_id'] for r in ref}
    assert len(set(ids))==len(ids)==4861 and len(set(sid.values()))==768
    assert {a:int(b) for a,b in [(r['scenario_id'],r['map_id']) for r in ref]}=={r['scenario_id']:int(r['map_id']) for r in table(Path('official/dev.csv'))}
    def use(a,k,ys,p):
        arr=np.array([ys[u] for u in ids],dtype=np.int8)
        assert len(ys)==4861 and np.isin(arr,range(4)).all()
        name=f'{a}_{k}'
        if name in data:assert np.array_equal(data[name],arr),(name,p,(data[name]!=arr).sum())
        data[name]=arr
        provenance.setdefault(name,[]).append([str(p),sha256(p.read_bytes()).hexdigest()])
    for n in ['history/paired_history.csv','tables/supplemental_cars.csv','vehicles.csv','extra_cars.csv']:
        p=H/n;q=table(p)
        assert len(q)==len(ids) and all(r.get('scenario_id',sid[key(r)])==sid[key(r)] for r in q)
        for col in q[0]:
            t=re.fullmatch('(29|31D|31|32)_([0-9]+)',col)
            if not t:continue
            a=t[1].rstrip('D');k=int(t[2]);k=k*1000 if k<1000 else k
            if k%1000:continue
            use(a,k,{key(r):int(r[col]) for r in q},p)
    for p in sorted((H/'data').glob('*.npz')):
        a,v=p.stem.split('_');k=int(v)
        with np.load(p,allow_pickle=False) as x:
            assert int(x['k'])==k and str(x['mode'])=='base'
            m=x['meta'];assert m.shape==(4861,10)
        use(a,k,{(int(r[0]),int(r[1]),int(r[3])):int(r[6]) for r in m},p)
    for a,root in [('31','../pilot_31/job/eval_all/D'),('32','../pilot_32/job/eval_all')]:
        for p in Path(root).glob('*.csv'):
            if not p.stem.isdecimal() or int(p.stem)%1000:continue
            q=table(p)
            assert len(q)==4861 and all(sid[key(r)]==r['scenario_id'] for r in q)
            use(a,int(p.stem),{key(r):int(r['y']) for r in q},p)
    known=np.logical_and.reduce([data[f'{a}_{k}']==0 for a in [29,31,32] for k in (50000,51000)])
    assert known.sum()==2339
    print('verified',len(data),'fixed',known.sum())
    for a in [29,31,32]:
        cell={int(n.split('_')[1]):int((q==0).sum()) for n,q in data.items() if n.startswith(str(a)+'_')}
        print(a,len(cell),max(cell.items(),key=lambda v:v[1]),'at1k;',cell.get(1000),'at50k;',cell.get(50000),'retained;',int((known&np.logical_and.reduce([data[f'{a}_{k*1000}']==0 for k in range(52,61)])).sum()))
    np.savez_compressed(H/'panel.npz',ids=ids,scenarios=[sid[i] for i in ids],fixed=known,**data)
    (H/'provenance.json').write_text(json.dumps(provenance,indent=1))
if __name__=='__main__':build()
