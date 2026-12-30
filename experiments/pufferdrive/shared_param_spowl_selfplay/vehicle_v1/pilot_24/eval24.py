"""Independent CPU evaluation. No training imports and no publication of evaluation data to the learner."""
from sim24 import *
from control24 import sealed,stop,bad
def old(k):
    if k==100000:return get('fast/parent.pt')
    p=Path(f'fast/ref/{k}.pt')
    if not p.exists():
        group='common' if k<100000 else 'D'
        v=get(f'../pilot_20/D/pilot_01/{group}/checkpoints/step-{k:08d}.pt')
        assert v['gradient_updates']==k
        save(p,policy_state(v['model'],False))
    return get(p)
def avg(ms):
    assert all(m.keys()==ms[0].keys() for m in ms)
    return {n:(torch.stack([m[n] for m in ms]).mean(0) if v.is_floating_point() else v) for n,v in ms[0].items()}
def live(k):
    r=get(f'fast/online/{k}.pt')
    assert r['run']==RUN and k==r['k'] and r['sha']==digest(r['model'])
    return policy_state(r['model'],True)
def index(v):
    a={(int(r['map_id']),r['scenario_id'],int(r['track_id'])):int(r['y']) for r in v}
    assert len(a)==len(v)
    return a
def read(pool,k):return index(rows(f'counts/{pool}/P24C/{k}.csv'))
def refs():
    l=lock('ref')
    freeze('reference',['eval24.py','fast/ref/reference.csv','sim24.py'])
    ref=rows('fast/ref/reference.csv')
    w=avg([old(k) for k in [80000,90000,100000]])
    for pool in ('dev','diagnostic'):
        ev(pool,'frozen_avg100',100000,w,False,'avg100')
        for mode in ('raw','avg100'):
            y=index([r for r in ref if r['pool']==pool and r['arm']=='D20' and r['mode']==mode and int(r['k'])==100000])
            obs=read(pool,100000) if mode=='raw' else index(rows(f'comparisons/{pool}/frozen_avg100/100000.csv'))
            assert obs==y,(pool,mode)
    save('fast/ref/frozen.pt',w)
    for k in (130000,140000):
        for pool in ('dev','diagnostic'):ev(pool,'D20',k,old(k),False)
    write('evidence/references.json',dict(avg=digest(w),raw_old=True,avg_match=True))
def count(x):return [sum(y==0 for y in x.values()),sum(y in (1,2) for y in x.values())]
def go():
    lockfile=lock('evaluate')
    freeze('evaluate',['eval24.py','control24.py','sim24.py','fast/ref/parts.csv','rosters/split.csv','plan24.py'])
    assert sha('fast/ref/parts.csv')=='2280d004ce77109981b2fc38e6f93cd517352d25c84d36b74d46617d41350788'
    parts=rows('fast/ref/parts.csv')
    records={}
    for k in [102000,105000,110000,120000,130000,140000]:
        while rd('evidence/latest.json')['step']<k:
            if Path('evidence/stop.json').exists():return
            time.sleep(4)
        w=live(k)
        pools=['dev'] if k<110000 else ['dev','diagnostic']
        v={}
        for pool in pools:
            ev(pool,'P24C',k,w,True)
            y=read(pool,k);v[pool]=count(y)
            assert y.keys()==read(pool,100000).keys()
            if k in [110000,120000]:
                f=index([r for r in parts if r['pool']==pool and r['arm']=='F' and r['mode']=='raw' and int(r['k'])==k])
                assert y.keys()==f.keys()
                v['F'+pool]=count(f)
        if k in [110000,120000]:
            v.update(confirmed=False,sha=digest(w))
            if bad(v):
                for pool in pools:ev(pool,'P24C',k,live(k),True,check=True)
                v['confirmed']=True
            records[str(k)]=v
            write('evidence/stop_review.json',dict(records=records,stop=bool(stop(records))))
            if stop(records):
                write('evidence/stop.json',records)
                return
        if k>=130000:
            av=avg([live(t) for t in [k-20000,k-10000,k]])
            save(f'fast/ref/P24avg{k}.pt',av)
            for pool in pools:ev(pool,'P24C_avg',k,av,True,'avg')
    assert not stop(records) and rd('evidence/latest.json')['step']==140000
    assert rd('evidence/references.json')['avg_match']
    p=old(100000);u=get('fast/ref/frozen.pt')
    tests=[('P24C',k,live(k),True,'raw') for k in (130000,140000)]+[('parent',100000,p,False,'raw'),('frozen_avg100',100000,u,False,'avg100')]
    sealed('evidence/final_lock.json',dict(run=RUN,confirm=[(dict(arm=a,k=k,v=digest(w),mode=mode)) for a,k,w,b,mode in tests],roster=rd('split.json')['confirm'],no_tuning=True))
    for a,k,w,b,mode in tests:ev('confirm',a,k,w,b,mode)
    write('evidence/finish_eval.json',dict(run=RUN,end=140000,confirm=4))
if __name__=='__main__':
    refs() if sys.argv[1]=='refs' else go()
