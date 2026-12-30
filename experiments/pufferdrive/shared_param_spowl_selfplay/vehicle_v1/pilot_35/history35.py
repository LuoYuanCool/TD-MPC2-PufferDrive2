"""Read-only historical results, isolated from collector, learner and sampling pool."""
from score35 import *
def prepare():
    root=Path('../pilot_34/job')
    old=root/'comparison'
    sources={}
    def mark(path):
        digest=sha256(path.read_bytes()).hexdigest()
        sources[str(path.resolve())]=digest
        return digest
    for f in ('sources.json','geometry.csv','history.csv'):mark(old/f)
    assert mark(old/'verified.npz')==json.loads((old/'sources.json').read_text())['job/comparison/verified.npz']
    h=dict(np.load(old/'verified.npz',allow_pickle=False))
    rows=pd.read_csv(old/'history.csv').to_dict('records')
    ids=h['ids']
    ref=pd.MultiIndex.from_arrays([ids[:,0],h['scenarios'],ids[:,1],ids[:,2]],names=ID)
    assert ref.is_unique and len(ref)==4861
    _,mid=np.unique(ids[:,0],return_inverse=True)
    for path in sorted((root/'eval_all').glob('*.json'),key=lambda f:int(f.stem)):
        k=int(path.stem);r=json.loads(path.read_text());mark(path)
        assert r['version']=='raw' and r['n']==4861 and r['k']==k and r['seed']==20261119 and r['split']=='dev'
        f=path.with_suffix('.csv')
        assert r['csv']==mark(f)
        cars=pd.read_csv(f,dtype={'scenario_id':str}).set_index(ID)
        assert cars.index.is_unique and len(cars)==len(ref)
        y=cars.loc[ref].y.to_numpy('i1')
        h[f'34_{k}']=y
        rows.append(dict(arm=34,step=k,per_car=True,**{n:r[n] for n in ['success','collision','offroad','timeout']}))
    for r in rows:
        assert sum(r[k] for k in ['success','collision','offroad','timeout'])==4861
        if not r['per_car']:continue
        y=h[f"{r['arm']}_{r['step']}"]
        assert tuple(np.bincount(y,minlength=4))==tuple(r[key] for key in ['success','collision','offroad','timeout'])
        r['full_maps']=int((np.bincount(mid,weights=(y!=0))==0).sum())
    assert h['29_130000'].size==h['31_155000'].size==h['31_350000'].size==4861
    np.savez_compressed(A/'verified.npz',**h)
    mark(A/'verified.npz')
    (A/'geometry.csv').write_bytes((old/'geometry.csv').read_bytes())
    pd.DataFrame(rows).sort_values(['arm','step']).to_csv(A/'history.csv',index=False)
    (A/'sources.json').write_text(json.dumps(sources,indent=2))
    print(pd.DataFrame(rows).groupby('arm').per_car.agg(['sum','count']))
if __name__=='__main__':prepare()
