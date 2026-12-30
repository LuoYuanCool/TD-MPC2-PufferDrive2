"""Rebuild checks from saved native tensors. No env, learner, optimizers or imports of experiment modules."""
import numpy as np,torch,json,hashlib,csv,glob
from pathlib import Path
def read(p):return json.loads(Path(p).read_text())
def array(*a):
    h=hashlib.sha256()
    for x in a:h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()
def get(p):return torch.load(p,weights_only=False,map_location='cpu',mmap=True)
def rows(p):return list(csv.DictReader(open('tables/'+p+'.csv')))
def check(b,r,q):
    assert b['m']==r['m'] and min(b['T'],r['T'])>q
    for k,n in [('x',q+1),('motion',q+1),('a',q)]:assert np.array_equal(b[k][:n],r[k][:n])
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
ids={r['id']:r for r in rows('native')}
assert len(ids)==len(rows('native'))<=12000
files=sorted(glob.glob('bulk/records/*.pt'));proof={};cache={}
for f in files:
    proof[f]=sha(f)
    for r in get(f):
        k=r['id'];v=ids[k];m=r['m'];t=r['t'];h=r['L'];n=r['T'];a=r['a'];p=r['pi'];x=r['x']
        assert k not in cache and v['source']==f and v['version']==r['version'] and m==int(v['map_id'])
        assert v['hash']==r['hash']==array(x,a) and n==len(x)==len(a)==len(p)==int(v['T']) and 0<n<=90 and r['y']==int(v['y']) in range(4)
        assert np.abs(x[:,-2]*90-(90-np.arange(n))).max()<1.e-4 and (x[:,1121:1124]==1).all()
        assert np.isfinite(r['motion']).all() and np.max(abs(a))<=1.
        mask=(np.arange(n)>=t)&(np.arange(n)<t+h)
        assert np.array_equal(a[~mask],p[~mask])
        assert int(mask.sum())==int(v['cover']) and (np.linalg.norm(a-p,axis=1)>=1.e-6).sum()==int(v['changed'])
        if mask.any():
            z=r['request']['action']
            if z.ndim==1:z=np.tile(z,(int(mask.sum()),1))
            else:z=z[:int(mask.sum())]
            if r['how'] in ['near','R']:z=np.clip(p[mask]+z,-1,1)
            elif r['how']=='mix':z=.9*z+.1*p[mask]
            assert np.array_equal(z,a[mask])
        cache[k]=r
assert set(cache)==set(ids)
d={r['map_id']:r for r in read('evidence/A.json')}
for m,row in d.items():
    b,g,l,o=(cache[row[k]] for k in ['auto','A1','low','A0'])
    t,e=row['t'],row['e'];check(l,g,t);check(b,g,e);check(o,g,t)
    assert g['y']==o['y']==0 and l['y']!=0 and b['y']!=0 and row['L']==t-e+1
    assert np.array_equal(g['a'][t+1:],g['pi'][t+1:]) and np.array_equal(l['a'][t:],l['pi'][t:])
for z in rows('entry'):
    b=cache[z['auto']];q=int(z['q']);assert (b['T']>q)==bool(int(z['reached'])) and array(b['a'][:q])==z['pre']
    if b['T']>q:assert array(b['x'][q])==z['x'] and array(cache[z['old']]['x'][q])==z['oldx']
for z in rows('candidates'):
    r=cache[z['id']];q=int(z['q']);check(cache[d[int(z['map_id'])]['auto']],r,q)
    if z['method']=='R':assert r['how']=='R'
    if int(z['clean']):assert cache[z['replay']]['hash']==r['hash'] and not r['y'] and cache[z['mix']]['y']==int(z['my'])
for z in rows('heldout'):
    r=cache[z['id']];b=cache[d[int(z['map_id'])]['auto']]
    if z['fallback']:assert r['id']==b['id']
    else:check(b,r,int(z['q']))
    assert r['y']==int(z['y']) and r['T']==int(z['T']) and r['hash']==z['hash']
for v in get('bulk/actor_demo.pt'):
    r=cache[v['id']];b=cache[d[v['map_id']]['auto']];q=v['q']
    check(b,r,q)
    assert array(b['x'][q])==v['xhash'] and array(b['a'][:q])==v['prefix'] and np.array_equal(b['x'][q],v['x'])
    assert np.array_equal(r['a'][q],v['target']) and np.linalg.norm(v['current']-v['target'])>=1.e-6
    assert not v['permit_train'] and not v['permit_value'] and r['t']==q and not r['y'] and v['future']==r['L']-1
for z in rows('after'):
    r,b=(cache[z[k]] for k in ('on_id','off_id'))
    assert r['m']==b['m']==int(z['map_id']) and r['how']==b['how']=='auto' and r['y']==int(z['on']) and b['y']==int(z['off'])
out=dict(files=proof,branches=len(cache),frames=sum(r['T'] for r in cache.values()),verified=True)
Path('evidence/raw.json').write_text(json.dumps(out,indent=2))
print('RAW_VERIFIED',out['branches'],out['frames'])
