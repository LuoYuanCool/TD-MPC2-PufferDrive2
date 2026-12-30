"""Frozen-version autonomous follow-ups, isolated from all collection and sampling."""
from sim26 import *
from collections import defaultdict
F=root/'eval/follow';F.mkdir(parents=True,exist_ok=True)
def wait(p):
 while not p.is_file():
    if (root/'STOP').exists():sys.exit(0)
    time.sleep(8)
def main():
 handle=lock('follow')
 legal,_=roster();ever={};group={};due=defaultdict(list)
 def first(tag,m,k,s):
    if (tag,m) in ever:return
    assert m in legal
    q=dict(**ident(m),tag=tag,k=k,first=s)
    ever[tag,m]=q
    for lag in [1000,5000,10000]:due[k+lag].append(q)
 with (root/'logs/events.jsonl').open() as events:
    for k in range(0,350000,1000):
        n=k+1000
        wait(root/f'snap/{n}.pt')
        a=rd(root/f'packets/{k}.json')
        for item in a['selected']:
            m=item['m'];group.setdefault(m,item)
            first('help',m,k,k)
        for r in rd(root/f'packets/{k}.rank.json')['trace']:
            if r['how']=='auto' and not r['y']:first('auto',r['m'],k,k)
        for r in a['auto']:
            if not r['y']:first('auto',r['map_id'],k,k)
        for s0 in range(k+1,n+1):
            r=json.loads(events.readline())
            assert r['s']==s0
            if 'N' in r['aux']:
                m=r['aux']['N']['maps'][0]['m']
                assert m==a['schedule'][str(s0)]
                first('teach',m,k,s0)
        f=F/f'{n}.json';st=online(n);v=digest(st);ids=sorted({q['map_id'] for q in due[n]})
        if f.exists():
            u=rd(f);assert u['version']==v and u['ids']==ids
            continue
        init(st)
        result={o['m']:o for o in drive([sample(m) for m in ids])}
        obs=[]
        for q in due[n]:
            m=q['map_id'];r=result[m];g=group.get(m,{})
            obs.append(dict(**q,at=n,lag=n-q['k'],elapsed=n-q['first'],y=r['y'],steps=r['T'],traj=r['hash'],
               delayed=g.get('delayed'),old=g.get('old'),assigned_at=g.get('k')))
        write(f,dict(k=n,run=RUN,version=v,ids=ids,observations=obs))
        write(F/'entries.json',dict(through=n,ever=list(ever.values()),group=group,
           not_due=sum(len(a) for j,a in due.items() if j>n)))
        print('FOLLOW',n,len(ids),len(obs),time.ctime())
if __name__=='__main__':main()
