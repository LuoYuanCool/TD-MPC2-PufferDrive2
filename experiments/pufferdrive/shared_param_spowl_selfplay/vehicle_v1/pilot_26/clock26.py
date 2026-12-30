"""Pure accounting for P26B. No checkpoint, model, map, SSH or scheduler access.
Default: test the calendar. --write: write a 350-row calendar.
Optional --audit: check a normalized per-COMMITTED-step CSV, recording gaps separately from zero opportunities.
This is an audit, not a training control or performance gate. Python >=3.9, stdlib only.
"""
import argparse,csv,sys
from collections import Counter
from pathlib import Path
BUDGET=350000
KEYS=('wm','h1','bridge_due','rank_due','teach_due','keep_due')
EVENTS=('wm','h1','bridge_due','rank_due','teach_due','keep_due','bridge_done','rank_effect','teach_effect','keep_effect')
def plan(s):
    if not 1<=s<=BUDGET:raise ValueError(s)
    k=s-1
    return (1,1,int(k%64==0),int((k%1000)%64==0),int(k%16==0),1)
def stage(s):
    return next(n for end,n in [(100000,'common'),(300000,'D'),(310000,'T1'),(330000,'R0'),(350000,'R0-LR')] if s<=end)
def windows():
    for start in range(1,BUDGET,1000):
        stop=start+999
        steps=list(range(start,stop+1))
        rows=[plan(s) for s in steps]
        d=dict(start=start,end=stop,stage=stage(start),packet_version=start-1)
        for i,n in enumerate(KEYS):
            due=[s for s,r in zip(steps,rows) if r[i]]
            d[n]=len(due)
            if n.endswith('_due') and n!='keep_due':
                d[n+'_first']=due[0]
                d[n+'_last']=due[-1]
        yield d
def verify():
    ws=list(windows())
    assert len(ws)==350
    assert [sum(w[k] for w in ws) for k in KEYS]==[350000,350000,5469,5600,21875,350000]
    assert all(w['rank_due']==16 and w['rank_due_first']==w['start'] and w['rank_due_last']==w['start']+960 for w in ws)
    assert all(w['teach_due']==(63 if i%2==0 else 62) for i,w in enumerate(ws))
    assert [ws[-1][k+'_last'] for k in ('bridge_due','rank_due','teach_due')]==[349953,349961,349985]
    assert [stage(s) for s in (1,100001,300001,310001,330001)]==['common','D','T1','R0','R0-LR']
    assert plan(1)==(1,1,1,1,1,1) and plan(1001)==(1,1,0,1,0,1)
    assert plan(100001)==(1,1,0,1,1,1) and plan(350000)==(1,1,0,0,0,1)
    return ws
def persist(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def audit(path,through):
    total=Counter();last=Counter();gap=Counter();run_id=None;count=0;first={}
    if not 1<=through<=BUDGET:raise ValueError('invalid terminal step')
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows=csv.DictReader(f)
        for i,r in enumerate(rows,1):
            if not run_id:run_id=r['run_id']
            if not run_id or r['run_id']!=run_id or r['arm']!='P26B' or int(r['s'])!=i:
                raise ValueError(('run/arm/order',i))
            z={n:int(r[n]) for n in EVENTS}
            if not all(v in (0,1) for v in z.values()):raise ValueError(('non-binary',i))
            if tuple(z[n] for n in KEYS)!=plan(i):raise ValueError(('missing path or mismatched clock',i))
            for a,b in [('bridge_done','bridge_due'),('rank_effect','rank_due'),('teach_effect','teach_due'),('keep_effect','keep_due')]:
                if z[a]>z[b]:raise ValueError(('effect outside slot',a,i))
                if z[a]:
                    first.setdefault(a,i)
                    gap[a]=max(gap[a],i-last[a]-1);last[a]=i
            total.update(z)
            count=i
    if count!=through:raise ValueError(('terminal step mismatch',count,through))
    for a in EVENTS[6:]:
        print(a,'count',total[a],'first',first.get(a,'NA'),'last',last.get(a,'NA'),'max_empty_updates',max(gap[a],count-last[a]))
    print('commit clock coverage only; the underlying tensors, activations and outcomes must be verified independently.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--write',action='store_true')
    p.add_argument('--audit',type=Path)
    p.add_argument('--through',type=int,default=BUDGET)
    a=p.parse_args()
    ws=verify()
    print('P26B planned', {k:sum(w[k] for w in ws) for k in KEYS})
    if a.write:persist(Path(__file__).with_name('P26B_clock.csv'),ws)
    if a.audit:audit(a.audit,a.through)
