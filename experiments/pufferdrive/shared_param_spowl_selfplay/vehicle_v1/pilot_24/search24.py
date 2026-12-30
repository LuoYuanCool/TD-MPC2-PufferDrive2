"""Paired 8-candidate test, with a disjoint pool and no evaluation feedback."""
from sim24 import *
def descriptor(m):
 r=initial(Path(s.TROOT),m);assert all(r[k]==v for k,v in ident(m).items())
 return np.array([r['initial_distance'],r['bearing_deg'],r['v0']])
def library(H):
 ids=sorted(m for m,h in H.items() if 'tape' in h and len(h['tape'])>=12)
 return ids,np.stack([descriptor(m) for m in ids])
def propose(m,b,H,lib,k,old8):
 ids,feat=lib;u=descriptor(m)
 diff=feat-u;diff[:,1]=(diff[:,1]+180)%360-180
 order=np.argsort(np.linalg.norm(diff/[30.,30.,5.],axis=1),kind='stable')
 nn=[ids[i] for i in order[:3]]
 rng=np.random.default_rng([20261228,k,m]);c=object.__new__(Cycle);c.rng=rng
 theta=(m%8)*math.pi/4
 base=[sample(m,0,3,'near',.18*np.array([math.cos(theta),math.sin(theta)],'f')),sample(m,0,3,'wide',rng.uniform(-1,1,2).astype('f'))]
 a=base+[full(m,H[n]['tape'][:v],'similar') for n in nn for v in (6,12)]
 if not old8:return a,nn
 legacy=base+[c.trial(b,i) for i in range(6)]
 return legacy,a,nn
def main():
 mutex=lock('retrieval');freeze('retrieval',['search24.py','sim24.py','tables/index.csv','rosters/legal.json'])
 sc=scope();init(get('fast/parent.pt'),False)
 if Path('evidence/search.json').exists():return
 H={k:h for k,h in get('fast/archive99.pt')['hist'].items() if k in set(sc['train'])}
 lib=library(H);assert not (set(sc['search'])&set(lib[0]))
 out=[];paired=[];store={};budget=0
 def run(js):
    nonlocal budget
    fresh={};keys=[]
    for j in js:
        v=j['action'];key=(j['m'],j['t'],j['L'],j['how']=='near',None if v is None else hasher(v))
        keys.append(key)
        if key not in store:fresh[key]=j
    if fresh:
        f=Path('fast/probe')/('search_'+str(budget)+'.pt')
        if f.exists():
            kk,rr=get(f);assert kk==list(fresh)
        else:
            rr=drive(list(fresh.values()));save(f,(list(fresh),rr))
        store.update(zip(fresh,rr));budget+=len(rr);assert budget<=1300
    return [store[k] for k in keys]
 screen=run([sample(m) for m in sc['search']]);failed=[b for b in screen if not yes(b)][:64]
 work=[];links=[]
 for b in failed:
    a,c,nn=propose(b['m'],b,H,lib,100000,True)
    for name,js in [('old',a),('retrieval',c)]:
        for i,j in enumerate(js):
            work.append(j);links.append((name,i,b,nn[(i-2)//2] if name=='retrieval' and i>=2 else -1))
 for (name,i,b,neighbor),r in zip(links,run(work)):
    out.append(dict(**ident(r['m']),arm=name,i=i,neighbor=neighbor,auto=b['y'],y=r['y'],T=r['T'],hash=r['hash'],how=r['how'],entry=r['t'],L=r['L']))
 for b in failed:
    m=b['m'];c={}
    for name in ['old','retrieval']:
        seen=set();c[name]=[]
        for v in out:
            if (v['map_id'],v['arm'])==(m,name):
                v['unique']=int(v['hash'] not in seen and v['hash']!=b['hash']);seen.add(v['hash'])
                c[name].append(v)
    limit=min(sum(v['T'] for v in group) for group in c.values())
    for name,group in c.items():
        for cut in [0,1]:
            used=0;pool=[]
            for v in group:
                if cut and used+v['T']>limit:break
                used+=v['T'];pool.append(v)
            good=[v for v in pool if v['y']==0 and v['unique']]
            pick=good[0] if good else dict(y=b['y'],i=-1)
            paired.append(dict(**ident(m),arm=name,cut=cut,frames=used,attempts=len(pool),unique=sum(v['unique'] for v in pool),solved=int(bool(good)),choice=pick['i'],selected_or_auto=pick['y'],acc=sum(v['y'] in [1,2] for v in pool),timeout=sum(v['y']==3 for v in pool)))
 s.table(Path('tables/search.csv'),out);s.table(Path('tables/search_pairs.csv'),paired)
 s.table(Path('tables/search_screen.csv'),[dict(**ident(b['m']),y=b['y'],T=b['T'],selected=int(any(x['m']==b['m'] for x in failed))) for b in screen])
 info=dict(screen=len(screen),fail=len(failed),count=budget,frames=sum(r['T'] for r in store.values()),status='diagnostic_only',solved={str(i)+a:sum(v['solved'] for v in paired if v['cut']==i and v['arm']==a) for i in [0,1] for a in ['old','retrieval']})
 write('evidence/search.json',info);print(info)
if __name__=='__main__':main()
