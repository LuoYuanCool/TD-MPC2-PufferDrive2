from pathlib import Path
import json,sys
import numpy as np
from cohorts17 import key,read,write,digest
from locate import root
tables=root/'tables'
tables.mkdir(exist_ok=True)
def ci(d,seed=191950):
    n=len(d)
    d=d.astype('f8')
    rng=np.random.default_rng(seed)
    sims=[]
    for start in range(0,10000,200):
        resamp=rng.integers(n,size=(200,n))
        offsets=np.arange(200)[:,None]*n
        weights=np.bincount((resamp+offsets).ravel(),minlength=n*200).reshape(200,n)
        sims.append(weights.astype('f8')@d)
    return np.percentile(np.concatenate(sims),[2.5,97.5],axis=0)
def bounds(table):
    # Calculate all paired CIs for this roster with the same map multiplicities.
    d=np.column_stack([x for r in table for x in r.pop('_metrics')])
    lo,hi=ci(d)
    for j,r in enumerate(table):
        for i,keyname in enumerate(('net','acc_delta','timeout_delta')):
            r[keyname+'_lo']=lo[j*3+i];r[keyname+'_hi']=hi[j*3+i]
    return table
def accident(y):return (y==1)|(y==2)
def pair(name,y,base,b,split,traffic):
    assert len(y)==len(b)
    s=y==0;old=b==0
    gain=s&~old;lost=~s&old
    n=len(s)
    r=dict(split=split,traffic=traffic,model=name,ref=base,n=n,
           safe=s.sum(),rate=s.mean(),ref_safe=old.sum(),keep=(s&old).sum(),rescued=gain.sum(),lost=lost.sum(),net=s.sum()-old.sum(),
           collision=(y==1).sum(),offroad=(y==2).sum(),accident=accident(y).sum(),acc_rate=accident(y).mean(),timeout=(y==3).sum(),timeout_rate=(y==3).mean(),
           dcoll=(y==1).sum()-(b==1).sum(),doff=(y==2).sum()-(b==2).sum(),
           acc_delta=accident(y).sum()-accident(b).sum(),timeout_delta=(y==3).sum()-(b==3).sum(),
           s2a=(old&accident(y)).sum(),s2t=(old&(y==3)).sum(),t2a=((b==3)&accident(y)).sum(),
           a2t=(accident(b)&(y==3)).sum(),a2s=(accident(b)&s).sum(),t2s=((b==3)&s).sum())
    assert r['rescued']-r['lost']==r['net'] and r['net']+r['acc_delta']+r['timeout_delta']==0
    r['_metrics']=[s.astype(int)-old,accident(y).astype(int)-accident(b),(y==3).astype(int)-(b==3)]
    return r
def extract(path,ids,field='y'):
    r=read(path)
    assert list(map(key,r))==ids
    y=np.array([int(i[field]) for i in r])
    assert np.isin(y,[0,1,2,3]).all()
    return y
def series(arm,steps,y):
    # First and recovered passes are mutually exclusive. Stable addition requires
    # the preceding failure followed by 3 successes (including current).
    rows=[];s=y==0
    old=np.zeros(len(y),bool)
    for i,k in enumerate(steps):
        now=s[:,i]
        prev=s[:,i-1] if i else np.zeros(len(y),bool)
        triple=s[:,i-2:i+1].all(1) if i>=2 else np.zeros(len(y),bool)
        added=triple&~s[:,i-3] if i>=3 else np.zeros(len(y),bool)
        rows.append(dict(arm=arm,k=k,n=len(y),safe=int(now.sum()),first=int((now&~old).sum()),recovered=int((now&old&~prev).sum()),
            lost=int((prev&~now).sum()),three=int(triple.sum()),stable_new=int(added.sum()),ever=int((old|now).sum()),
            never=int((~old&~now).sum()),always=int(s[:,:i+1].all(1).sum()),s2a=int((prev&accident(y[:,i])).sum()),
            t2a=int(((y[:,i-1]==3)&accident(y[:,i])).sum()) if i else 0))
        old|=now
    return rows
def development():
    cases=read(root/'eval/rosters/dev.csv');ids=list(map(key,cases))
    steps=[5000,10000,20000,30000,40000,50000,100000,120000,200000]+list(range(250000,350001,10000))
    labels={};dev=[];prog=[];history=[];costs=[];avg=[]
    for arm in ['H','B0','B1','C0','C1']:
        t=steps[:6] if arm.startswith('B') else steps
        labels[arm]={}
        for k in t:
            parent='B1' if k<=10000 and arm.startswith('C') else arm
            p=root/f'dev/{parent}/{k}.csv'
            assert digest(p)==json.loads(p.with_suffix('.json').read_text())['csv']
            labels[arm][k]=extract(p,ids)
        y=np.stack(list(labels[arm].values()),1)
        prog+=series(arm,t,y)
        if len(t)>6:history+=series(arm,t[-11:],y[:,-11:])
    for k in steps:
        tab=[pair(a,q[k],'H',labels['H'][k],k,'womd') for a,q in labels.items() if k in q]
        for a,b in [('C1','C0'),('C0','B1'),('B1','B0'),('C1','B1')]:
            if k in labels[b]:tab.append(pair(a,labels[a][k],b,labels[b][k],k,'womd'))
        dev+=bounds(tab)
    for interval,nodes in [('selection',steps[3:6]),('late',steps[-11:])]:
        for a,b in [('C1','H'),('C0','H'),('C1','C0'),('C1','B1'),('C0','B1'),('B1','B0')]:
            if nodes[-1] not in labels[b]:continue
            u,v=[np.stack([labels[arm][i] for i in nodes],1) for arm in [a,b]]
            s=u==0;r=v==0
            def triples(x):return x[:,2:]&x[:,1:-1]&x[:,:-2]
            def new(x):return triples(x)[:,1:]&~x[:,:-3]
            vec={}
            for f,x in [('net',s.astype(int)-r),('rescue',s&~r),('loss',r&~s),('acc',accident(u).astype(int)-accident(v)),('timeout',(u==3).astype(int)-(v==3)),
                        ('triple',triples(s).astype(int)-triples(r)),('always',s.all(1).astype(int)-r.all(1)),('never',(~s).all(1).astype(int)-(~r).all(1))]:
                vec[f]=x.mean(1) if x.ndim>1 else x
            if len(nodes)>3:vec['new']=(new(s).astype(int)-new(r)).mean(1)
            lo,hi=ci(np.column_stack(list(vec.values())))
            one=dict(interval=interval,model=a,ref=b)
            for i,(n,v) in enumerate(vec.items()):one.update({n:v.sum(),n+'_lo':lo[i],n+'_hi':hi[i]})
            if len(nodes)==3:one.update(new='',new_lo='',new_hi='')
            avg.append(one)
    timing=read(tables/'timing.csv')
    for t in [3000,6000,9000,11000,12000,13000]:
        current={a:max(int(r['k']) for r in timing if r['a']==a and float(r['budget'])<=t) for a in ('H','C0','C1')}
        for a,k in current.items():
            row=pair(a,labels[a][k],'H',labels['H'][current['H']],t,'womd')
            costs.append(dict(**row,k=k,ref_k=current['H']))
    write(tables/'dev_pairs.csv',dev);write(tables/'dev_growth.csv',prog);write(tables/'late_growth.csv',history)
    write(tables/'averages.csv',avg);write(tables/'equal_time.csv',bounds(costs))
    y=[extract(root/('formal/base' if j<1 else 'formal/A')/f'dev{j}.csv',ids) for j in range(-1,10)]
    write(tables/'correction.csv',bounds([pair(j*256,q,'ema',y[0],'dev','womd') for j,q in enumerate(y)]))
    write(tables/'correction_growth.csv',series('P_A',list(range(0,2561,256)),np.stack(y,1)))
    print('DEVELOPMENT_OK')
if __name__=='__main__' and 'dev' in sys.argv:development()

models=['H_raw','M_raw','P_raw','H_ema','M_ema','P_ema','H_A','P_A']
contrasts=[('H_raw','H_raw'),('P_raw','H_raw'),('M_raw','H_raw'),('P_raw','M_raw'),('H_ema','H_raw'),('P_ema','H_ema'),('M_ema','H_ema'),
           ('P_ema','M_ema'),('P_ema','P_raw'),('M_ema','M_raw'),('H_A','H_ema'),('P_A','P_ema'),('P_A','P_raw'),('P_A','H_A')]
def strata(rows):
    dist,angle=np.array([[float(r['initial_distance']),abs(float(r['bearing_deg']))] for r in rows]).T
    groups={'near_turn':(dist<30)&(angle>=25),'mid_turn':(dist>=30)&(dist<100)&(angle>=25),
        'short_small':(dist<100)&(angle<25),'long':dist>=100}
    assert (sum(groups.values())==1).all()
    groups['short_turn']=(dist<100)&(angle>=25)
    groups['mid_45_90']=(dist>=30)&(dist<100)&(angle>=45)&(angle<=90)
    groups['low_speed']=np.array([float(r['v0'])<2 for r in rows])
    return groups
def final():
    lock=json.loads((root/'eval/rosters/lock.json').read_text())
    splits=list(lock['sizes'])
    assert sum(lock['sizes'].values())==9462
    tab=[];detail=[];scores=[];micro=[]
    for tr in ['womd','self']:
        pool={};allids=[]
        for sp in splits:
            rp=root/f'eval/rosters/{sp}.csv'
            rows=read(rp)
            assert len(rows)==lock['sizes'][sp] and digest(rp)==lock['hashes'][sp]
            ids=list(map(key,rows))
            assert len(ids)==len(set(ids))
            allids.extend(i[1] for i in ids)
            data={}
            for a in models:
                p=root/f'eval/{sp}/{tr}/{a}.csv'
                q=json.loads(p.with_suffix('.json').read_text())
                assert digest(p)==q['output'] and q['manifest']==digest(rp)
                y=extract(p,ids,'outcome')
                assert list(np.bincount(y,minlength=4))==q['counts']
                data[a]=y
                if sp=='dev' and tr=='womd':
                    if a.endswith('_raw'):
                        f=root/'dev'/dict(P='C1',H='H',M='C0')[a[0]]/'350000.csv'
                    elif a=='P_A':f=root/'formal/A/dev9.csv'
                    elif a=='P_ema':f=root/'formal/base/dev-1.csv'
                    else:f=None
                    if f:assert np.array_equal(y,extract(f,ids))
            pool[sp]=(rows,data)
        assert len(allids)==len(set(allids))
        for label,part in [('external',splits[1:]),('all',splits)]:
            pool[label]=([r for s in part for r in pool[s][0]],{a:np.concatenate([pool[s][1][a] for s in part]) for a in models})
        for sp,(rows,data) in pool.items():
            for a,y in data.items():
                scores.append(dict(traffic=tr,split=sp,model=a,n=len(rows),safe=int((y==0).sum()),rate=float((y==0).mean()),
                  collision=int((y==1).sum()),offroad=int((y==2).sum()),acc=int(accident(y).sum()),timeout=int((y==3).sum()),
                  accident_rate=accident(y).mean(),timeout_rate=(y==3).mean()))
            tab+=bounds([pair(a,data[a],b,data[b],sp,tr) for a,b in contrasts])
            if sp in ['replication','external','dev']:
                for group,z in strata(rows).items():
                    detail+=bounds([dict(**pair(a,data[a][z],b,data[b][z],sp,tr),group=group) for a,b in contrasts])
            if sp in splits:
                for j,r in enumerate(rows):
                    micro.append(dict(**r,split=sp,traffic=tr,**{a:int(data[a][j]) for a in models}))
            if sp=='replication':
                assert len(rows)==3072
                if tr=='womd':
                    assert (data['H_raw']==0).sum()==2516 and (data['H_A']==0).sum()==2720
                print(tr,sp,{a:np.bincount(y,minlength=4).tolist() for a,y in data.items()})
    write(tables/'scores.csv',scores)
    write(tables/'formal_pairs.csv',tab)
    write(tables/'strata.csv',detail)
    write(tables/'maps.csv',micro)
    print('FINAL_OK',len(micro),len(tab))
if __name__=='__main__' and 'final' in sys.argv:final()
