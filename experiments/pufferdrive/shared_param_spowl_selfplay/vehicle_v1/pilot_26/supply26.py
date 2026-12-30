"""Cover first assisted success even outside the per-round limit of eight full re-tests."""
from sim26 import *
from collections import defaultdict
from follow26 import wait
def main():
 guard=lock('supply')
 folder=root/'eval/supply'
 folder.mkdir(exist_ok=True,parents=True)
 seen=set();due=defaultdict(list)
 for k in range(0,350000,1000):
    n=k+1000
    wait(root/f'eval/follow/{n}.json')
    a=rd(root/f'packets/{k}.json')
    chosen={r['m'] for r in a['selected']}
    for r in a['trials']:
        m=r['map_id']
        if r['y'] or not r['changed'] or m in seen:continue
        seen.add(m)
        if m in chosen:continue
        for lag in (1000,5000,10000):due[k+lag].append((m,k))
    if not due[n]:continue
    dst=folder/f'{n}.json';ids=sorted({m for m,_ in due[n]})
    ref=rd(root/f'eval/follow/{n}.json')
    if dst.exists():
        assert rd(dst)['ids']==ids and rd(dst)['version']==ref['version']
        continue
    st=online(n);assert digest(st)==ref['version']
    init(st);out={r['m']:r for r in drive([sample(m) for m in ids])}
    obs=[dict(**ident(m),k=b,at=n,lag=n-b,y=out[m]['y'],steps=out[m]['T'],traj=out[m]['hash']) for m,b in due[n]]
    write(dst,dict(run=RUN,version=digest(st),ids=ids,observations=obs))
    print('SUPPLY',n,len(obs),flush=True)
 write(root/'proof/supply_done.json',dict(through=n,first=len(seen)))
if __name__=='__main__':main()
