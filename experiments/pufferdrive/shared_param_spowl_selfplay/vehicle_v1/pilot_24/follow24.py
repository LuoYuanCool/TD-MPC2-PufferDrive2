"""Read-only retention monitoring. Never consumed by candidate selection, memory or training."""
from sim24 import *
from eval24 import live
def run():
    mutex=lock('retention_eval')
    freeze('retention_eval',['follow24.py','sim24.py','rosters/legal.json','plan24.py'])
    legal=set(scope()['train'])
    out=Path('tables/follow');out.mkdir(exist_ok=True)
    for k in range(101000,140001,1000):
        while rd('evidence/latest.json')['step']<k or (k<140000 and not Path(f'fast/pairs/{k}.done.json').exists()):
            if Path('evidence/stop.json').exists():return
            time.sleep(5)
        if (out/f'{k}.json').exists():
            assert sha(out/f'{k}.csv')==rd(out/f'{k}.json')['hash']
            continue
        start=time.monotonic()
        v=live(k);version=digest(v)
        existing={}
        if k<140000:
            meta=rd(f'fast/pairs/{k}.done.json')
            assert meta['version']==version
            m=rd(f'fast/pairs/{k}.monitor.json')
            for r in rd(f'fast/pairs/{k}.trace.json'):
                if r['how']=='auto':existing[r['m']]=dict(y=r['y'],T=r['T'],hash=r['hash'])
            for r in m['forks']:
                if r['how']=='auto':existing[r['map_id']]=dict(y=r['y'],T=r['T'],hash=r['hash'])
            assert {str(i):t['y'] for i,t in existing.items()}==m['auto']
        obs=defaultdict(dict)
        for delay in [1000,5000,10000]:
            u=k-delay
            if u<100000:continue
            while not Path(f'evidence/audit_{u}.json').exists():time.sleep(2)
            for r in rows(f'fast/pairs/{u}.seq.csv'):
                assert int(r['step'])<=k
                obs[int(r['map_id'])][u]=r['origin']
        assert set(obs)<=legal
        missing=sorted(set(obs)-set(existing))
        init(v,True)
        results=[]
        for i in range(0,len(missing),128):
            for r in drive([sample(j) for j in missing[i:i+128]]):
                results.append(dict(map_id=r['m'],y=r['y'],T=r['T'],hash=r['hash']))
        added={r['map_id']:r for r in results}
        assert len(added)==len(missing)
        outcomes={**existing,**added};data=[]
        for m,origins in sorted(obs.items()):
            z=outcomes[m]
            for u,source in origins.items():
                data.append(dict(**ident(m),k=k,origin=u,delta=k-u,source=source,reused=int(m in existing),y=z['y'],steps=z['T'],trace=z['hash'],version=version))
        assert len(data)==len(set((t['map_id'],t['origin']) for t in data))
        s.table(out/f'{k}.csv',data)
        info=dict(k=k,hash=sha(out/f'{k}.csv'),version=version,requests=len(data),distinct=len(obs),reused=len(obs)-len(missing),extra_monitor=len(added),frames=sum(r['T'] for r in results),seconds=time.monotonic()-start)
        write(out/f'{k}.json',info);print('FOLLOW',k,info['requests'],info['extra_monitor'],flush=True)
    write('evidence/follow_eval.json',dict(last=k,monitor_only=True,total=40))
if __name__=='__main__':run()
