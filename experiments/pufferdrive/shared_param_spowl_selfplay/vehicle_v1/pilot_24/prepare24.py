"""Immutable, legal 99k archive and disjoint rosters. Only histories <= the parent."""
import torch,numpy as np,os,json,hashlib,csv,time
from pathlib import Path
from collections import Counter
def get(p):return torch.load(p,weights_only=False,map_location='cpu',mmap=True)
def rd(f):return json.loads(Path(f).read_text())
def rows(f):return list(csv.DictReader(open(f)))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
 p=Path(p);z=p.with_suffix('.tmp');z.write_text(json.dumps(x,indent=2));z.replace(p)
def save(p,x):
 p=Path(p);z=p.with_suffix('.tmp');torch.save(x,z);z.replace(p)
def layer(h):
 if not h:return 'first'
 if 'tape' not in h:return 'never'
 if h['y']:return 'regressed'
 if h['first']>=90000:return 'recent'
 return 'switch' if h['switches'] else 'stable'
def verifytraj(r):
 x,a=r['x'],r['a'];n=len(x)
 assert len(a)==n==r['T'] and 0<n<=90 and not r['y']
 assert np.isfinite(x).all() and np.max(abs(a))<=1 and np.max(abs(x[:,-2]*90-(90-np.arange(n))))<1e-4
 assert np.all(x[:,1121:1124]==1)
def make():
 p=Path('../pilot_23');old=p/'bulk/D20/pairs/99000.pt'
 assert sha(old)==rd('rosters/probe.json')['input_sha256']['bulk/D20/pairs/99000.pt']
 u=rd('split.json');elig=set(u['uniform']);lookup=rows('rosters/split.csv')
 assert len(elig)==6673 and len({r['scenario_id'] for r in lookup})==len(lookup)==8721
 assert {int(r['map_id']) for r in lookup if r['pool']=='uniform'}==elig
 for f in Path('eval/rosters').glob('*.csv'):
  assert not {r['scenario_id'] for r in lookup if r['pool']=='uniform'}&{r['scenario_id'] for r in rows(f)}
 pre=get(old);h=pre['hist']
 assert len(h)==5811 and len(pre['mem'])==906 and sum(len(r['x']) for r in pre['mem'].values())==4478
 probe={r['map_id'] for r in rd('rosters/probe.json')['roster']}
 used={int(r['map_id']) for r in rows(p/'tables/native.csv')}
 common={r['m'] for r in rd('bulk/history/100000.trace.json')}
 common.update(r['m'] for r in rd('bulk/history/100000.json')['protect']['autonomous'])
 past=set(rd(p/'rosters/p0.json')['excluded'])-common
 assert len(probe)==512 and not probe&(used|common|past) and len(used)==466
 active=elig-(probe|used|past)
 rg=np.random.default_rng(20261224)
 candidates=rg.permutation(sorted(active-common)).tolist()
 wire=[m for m in candidates if 'tape' in h.get(m,{})][:8]
 search=[m for m in candidates if layer(h.get(m)) in ('never','first')][:192]
 train=sorted(active-set(wire+search))
 assert set(train).isdisjoint(set(search+wire)|probe|used|past)
 rh={m:r for m,r in h.items() if r.get('tape') is not None}
 assert (len(rh),sum(len(r['tape']) for r in rh.values()),np.median([len(r['tape']) for r in rh.values()]),sum(r['y']!=0 for r in rh.values()))==(4750,219573,45,340)
 print('scope',len(train),len(common),len(common-set(train)),len(past),len(search),len(wire))
 scope=dict(train=train,wire=wire,search=search,probe=sorted(probe),old=sorted(used),diagnosis=sorted(past),common=sorted(common),common_excluded=sorted(common-set(train)),counts=dict(Counter(layer(h.get(m)) for m in train)))
 write('rosters/legal.json',scope)
 source=Path('../pilot_20/bulk/D/pairs')
 cache=Path('cache/history');cache.mkdir(exist_ok=True)
 lines=[];kept=0;take=set(train)
 for k in sorted({r['last'] for r in rh.values()},reverse=True):
    f=source/f'{k}.success.pt';dst=cache/f'{k}.pt'
    if not dst.exists():
        data=get(f);pack={}
        for m,r in rh.items():
            if r['last']!=k:continue
            row=data[m];assert row['m']==m and row['how']=='auto' and np.array_equal(row['a'],r['tape'])
            verifytraj(row)
            if m in take:pack[m]=dict(row,version=k)
        save(dst,pack)
    bank=get(dst);kept+=len(bank)
    lines.extend(dict(map_id=m,k=k,n=row['T'],hash=row['hash'],layer=layer(h[m])) for m,row in bank.items())
    if k%5000==0:print('indexed',k,kept,time.ctime())
 assert kept==len(take&rh.keys())
 mem={m:d for m,d in pre['mem'].items() if m in take}
 with open('tables/index.csv','w') as o:
    w=csv.DictWriter(o,fieldnames=list(lines[0]));w.writeheader();w.writerows(lines)
 out=dict(verified=4750,kept=kept,frames=sum(r['n'] for r in lines),mem=len(mem),sparse_frames=sum(len(r['x']) for r in mem.values()),regressed=sum(r['layer']=='regressed' for r in lines),sources=len(list(cache.glob('*.pt'))),manifest=sha('tables/index.csv'))
 print('INDEX',out);write('evidence/index.json',out)
if __name__=='__main__':make()
