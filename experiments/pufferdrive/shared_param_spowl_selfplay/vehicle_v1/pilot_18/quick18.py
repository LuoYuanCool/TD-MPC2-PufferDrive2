"""Only the short diagnosis uses Pilot17 shared data. Historical A and D run no training."""
from sim18 import *
from learn18 import update
from time import time

def run(method):
    assert method in ['B','C','E','F','G']
    m=frozen(P)
    q=ROOT/'quick'
    folder=q/method
    fixed=q/(method+'_fixed')
    folder.mkdir(exist_ok=True);fixed.mkdir(exist_ok=True)
    cache=get(P/'cache.pt')
    groups={int(r['map_id']):r for r in read(P/'base.csv')}
    agenda=load(P/'plan.json')
    cfg=load(P/'stats/calibration.json')['config']
    part=get(P/'data0.pt')
    assert part['source']==digest(P/'warm.pt')
    start=time()
    if not (folder/'round1.pt').exists():
        update(get(P/'warm.pt'),cache,[part],part['demo'],method,cfg,folder,1,groups)
    ck=get(folder/'round1.pt')
    if not (folder/'data1.pt').exists():
        piece,rows=collect(P,folder,1,ck,cache['base'],agenda,[part])
    else:
        piece=get(folder/'data1.pt')
        rows=read(folder/'auto1.csv')
    assert piece['source']==digest(folder/'round1.pt')
    if not (folder/'dev1.csv').exists():measure(folder,1,ck['head'],rows)
    parts=[part,piece]
    # Only the correction examples change. Identical accumulated protection set and optimizer state.
    for dest,d in [(folder,piece['demo']),(fixed,part['demo'])]:
        if not (dest/'round2.pt').exists():
            update(get(folder/'round1.pt'),cache,parts,d,method,cfg,dest,2,groups)
        if not (dest/'dev2.csv').exists():
            measure(dest,2,get(dest/'round2.pt')['head'])
    print('QUICK_DONE',method,round(time()-start,1))

if __name__=='__main__':run(sys.argv[1])
