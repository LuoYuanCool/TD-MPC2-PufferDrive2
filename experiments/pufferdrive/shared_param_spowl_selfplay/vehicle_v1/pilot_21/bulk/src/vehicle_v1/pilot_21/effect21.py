from panel21 import *
def audit_directions(end):
 rows=[];tab=[];parts=[];hist={}
 for k in range(100000,end,1000):
    p=out/f'actionchecks/D/{k}.csv'
    if p.exists():rows.extend(read(p))
 for k in list(range(100000,end,10000))+[None]:
    z=[r for r in rows if k is None or k<int(r['step'])<=k+10000]
    sub=lambda key:np.array([float(r[key]) for r in z])
    valid=np.array([r['batch_protection']=='True' for r in z])
    delta=sub('final')-sub('candidate')
    harmful=sub('candidate')>sub('threshold')
    for nm,keep in [('all',np.ones(len(z),bool)),('active_batch',valid),('beyond',harmful),('safe',~harmful),('saturated',sub('saturated')>0)]:
        idx=np.where(keep)[0]
        tab.append(dict(start=k or 'all',part=nm,n=len(idx),maps=len(set(z[i]['m'] for i in idx)),
           improved=(delta[idx]<-1e-6).sum(),unchanged=(abs(delta[idx])<=1e-6).sum(),worse=(delta[idx]>1e-6).sum(),
           physical_violations=harmful[idx].sum(),cleared=((sub('final')<=sub('threshold'))&harmful&keep).sum(),
           new=((sub('final')>sub('threshold'))&~harmful&keep).sum(),improved_maps=len({z[i]['m'] for i in idx if delta[i]<-1e-6})))
 write(out/'physical.csv',tab)
 for a in arms:
    score=collections.Counter()
    first=[];seen=set()
    for k in range(100000,end,1000):
        q=get(base(a)/'data'/f'{k}.json')
        for r in q['rows']:
            if 'ids' in r:
                score['rank']+=1
                score['rank_graph']+=r['graph']
                score['nonzero']+=r['impact']>max(1e-9,5*r['noise'])
            if r.get('keep_n') or r.get('joint'):
                score['checks']+=1
                score['has_direction']+=int(bool(r.get('guards',r.get('directed'))))
                score['protected']+=int(r.get('protect_effective',False))
                score['old_keep_pi']+=int(r.get('pi_effect',0)>0)
                score['old_keep_enc']+=int(r.get('enc_effect',0)>0)
            if r.get('entries'):
                key=r['segment']
                if key not in seen:first.append(r);seen.add(key)
        if a!='D':continue
        meta=get(R/f'bulk/{a}/pairs/{k}.json')
        trace=get(R/f'bulk/{a}/pairs/{k}.trace.json')
        for tag in ['entry','recheck','previous','protect']:
            q=[v for v in trace if v.get('cat')==tag]
            assert len(q)==meta['credits'].get(tag,0)
            parts.append(dict(k=k,name=tag,n=len(q),extra=sum(v['extra'] for v in q),steps=sum(v['T'] for v in q)))
    hist[a]=dict(score)
    if a=='D':hist[a]['first_treatment']=dict(count=len(first),near=sum(v['closer'] for v in first),away=sum(v['distance1']>v['distance0']+1e-8 for v in first),hidden=sum(v['rescue_effect']>0 for v in first),
              single=sum(v['independent'] for v in first),overlap=sum(v['old_violations']>0 for v in first))
 write(out/'added.csv',parts)
 dump('mechanisms.json',hist)
 print('MECHANISMS',hist)
if __name__=='__main__':audit_directions(int(sys.argv[1]))
