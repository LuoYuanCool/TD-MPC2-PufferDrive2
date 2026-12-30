"""Independent reconciliation of the committed prefix, K writes, clock and gate records."""
from pathlib import Path
import csv,json,hashlib,os
import numpy as np
from clock34 import tick,FOLLOW
J=Path('job');L=J/'logs'
def read(path):return json.loads(path.read_text())
def lines(p):
    if p.is_file():
        with p.open() as f:
            for row in f:
                if row.endswith('\n'):yield json.loads(row)
def reconcile():
    ck=read(J/'ck/latest.json');n=ck['k']//1000*1000
    if n==0:return
    G={v['s']:v for v in lines(L/'gates.jsonl') if v['s']<=n}
    births=list(lines(L/'enroll.jsonl'))
    snaps={p['k']:p for p in lines(L/'checkpoints.jsonl') if p['k']<=n}
    stats=[];d=np.memmap(L/'K.f32',dtype='f',mode='r',shape=(n,2,517,2))
    expected=np.zeros((517,2),'f')
    for j,r in enumerate(lines(L/'summary.jsonl')):
        k=1000*(j+1)
        if k>n:break
        assert r['k']==k and k in G
        a=d[k-1000:k];after=a[:,1].copy();events=[];current=[]
        for s in range(k-999,k+1):
            if s not in G:continue
            t=G[s];i=t['win'];c=t['c'];y=t['scores'];events.append(t)
            assert t['written']==bool(i) and abs(c-(np.clip(t['d'],-.35,.35)-t['d']))<1.e-9
            if y:
                candidates=[l for l,q in enumerate(y) if q['deltaS']>0 and q['deltaS']>q['deltaI']]
                choice=max(candidates,key=lambda l:(y[l]['deltaS']-y[l]['deltaI'],y[l]['deltaS'],-y[l]['cost'],-l)) if candidates else 0
                assert choice==i and all(q['deltaS']==q['gained']-q['lost'] for q in y)
            else:assert s!=1 and not i and not c
            if i:after[s-k+999,516 if i==1 else 512,0]+=np.float32(i*c)
            current.append(s)
        assert G[k]['final']==snaps[k]['actor']
        assert np.array_equal(a[0,0],expected) and np.array_equal(a[1:,0],after[:-1]),('K continuity',k)
        expected=after[-1].copy()
        npair=r['independent']['pairs'];p=r['packet'];q=r['period'];eligible=p['eligible']
        mag=np.linalg.norm(a[:,1]-a[:,0],axis=(1,2))
        assert np.isfinite(mag).all() and int(np.count_nonzero(mag))==q['K_delta_nonzero']
        assert q['gate_decision']==len(events) and q['gate_accept']==sum(bool(t['win']) for t in events)
        assert q['pair_count_sum']==npair['total']==8000 and q['joint_solve']==q['drift_step']==q['wm_commit']==q['pi_commit']==q['readout_commit']==1000
        assert q['group_refresh']==125 and len(events)<=2
        budget=sum(p['ledger'].values())+sum(t['real'] for t in events)
        assert budget<=696 and sum(p['ledger'].values())+G[k]['real']<=600
        stats.append(dict(k=k,rolls=budget,real_decisions=sum(t['real']>0 for t in events),measured_accepts=sum(t['action'][0]>0 for t in events),
          historical_pairs=npair['unique'],raw_flips=eligible.get('flip',0),raw_joint=p['joint'],new_teachers=p['winners'],
          old_maps=p['anchors'],response_sets=p['responses'],K_final_norm=float(np.linalg.norm(expected)),K_write=int(np.count_nonzero(mag)),
          K_mean=float(mag.mean()),K_peak=float(mag.max()),held_hit=r['holdout']['hits'],held_n=r['holdout']['valid'],
          packet_s=p['elapsed'],**q))
    assert len(stats)==n//1000
    dst=J/'tables/mechanisms.csv'
    with dst.with_suffix('.tmp').open('w') as f:
        out=csv.DictWriter(f,fieldnames=stats[0].keys());out.writeheader();out.writerows(stats)
    dst.with_suffix('.tmp').replace(dst)
    due={(v['k'],v['m'],h) for v in births for h in FOLLOW if v['k']+h<n}
    done={(v['k'],v['m'],v['gap']) for v in lines(L/'follow.jsonl') if v['check']<n}
    assert due==done
    print('VERIFIED',n,'packets',len(stats),'K writes',sum(z['K_write'] for z in stats),'decisions',len(G),'due',len(due))
if __name__=='__main__':reconcile()
