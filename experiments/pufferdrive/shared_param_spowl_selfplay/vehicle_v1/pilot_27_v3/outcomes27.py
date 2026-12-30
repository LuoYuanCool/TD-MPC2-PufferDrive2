"""Fixed-cohort trajectories, exact paired transition tables and scenario-level bootstrap."""
from metrics27 import *

def cmp_cluster(a,b,**meta):
 # same ordered 384 scenarios, repeated across checkpoints. Do not resample checkpoint visits.
 a,b=np.array(a),np.array(b);assert a.shape==b.shape and a.ndim==2
 v=np.stack([(b==0).sum(0)-(a==0).sum(0),np.isin(b,[1,2]).sum(0)-np.isin(a,[1,2]).sum(0)],1)
 values,c=np.unique(v,axis=0,return_counts=True)
 boot=np.random.default_rng(271280).multinomial(a.shape[1],c/a.shape[1],size=10000)@values
 low,high=np.percentile(boot,[2.5,97.5],axis=0)
 return dict(**meta,blocks=len(a),maps=a.shape[1],left_success=int((a==0).sum()),right_success=int((b==0).sum()),lo=low[0],hi=high[0],lo_inc=low[1],hi_inc=high[1],
    changed_maps=np.any((a==0)!=(b==0),0).sum(),**diff(a.flatten(),b.flatten()))
def shadows(n):
 rows=defaultdict(list);prior=None
 for k in 'AB':
    store=defaultdict(list);effect=defaultdict(list)
    for r in range(16,n+1,16):
        d=job/k/f'{r:03d}';q=rd(d/'shadow.json');z=rd(d/'shadow_lock.json');h=q['audit']
        assert all(z[i]==q[i] for i in z)
        ids=list(ys(d/'audit.csv'))
        if prior:assert ids==prior
        prior=ids
        for l,b in [('origin','actual'),('origin','G'),('origin','GM'),('G','GM'),('G','actual'),('NoM','GM'),('Stop','GM')]+[('A_match_'+j,'B_match_'+j) for j,v in q['matches'].items() if v.get('matched')]:
            t=store[l,b];t.append((h[l],h[b]))
            for (m,s,u),y1,y2 in zip(ids,h[l],h[b]):rows['shadow_cases'].append(dict(arm=k,r=r,left=l,right=b,m=m,scenario=s,track=u,x=y1,y=y2))
        for p in q['risk']:
            # use independent tape, count the committed solution once per K map
            if p['chosen']:
                g=p['signal']
                effect['origin' if p['name']=='origin' else ('negative' if g<0 else 'zero' if not g else 'positive')].append(p)
    for (l,b),v in store.items():
        a,c=zip(*v);rows['shadow_summary'].append(cmp_cluster(a,c,arm=k,left=l,right=b))
    for label,v in effect.items():
        rows['risk_summary'].append(dict(arm=k,signal=label,N=len(v),unique=len({x['m'] for x in v}),mean_fail=np.mean([x['fail_rate'] for x in v]),mean_rms=np.mean([x['rms'] for x in v]),lost=sum(x['y']!=0 for x in v),incident=sum(x['y'] in (1,2) for x in v)))
 for label,q in rows.items():save(label,q)

def rollouts(n):
 tables=defaultdict(list);I=job/'init';final=job/'final'
 Y0=ys(I/'dev.csv');assert len(Y0)==768 and sum(x==0 for x in Y0.values())==663
 tables['curve'].append(dict(cohort='dev',arm='C0',r=0,**counts(Y0.values())))
 def paired(label,dct,r,cohort):
    ordered=sorted(dct[next(iter(dct))])
    for m in ordered:
        t=dict(cohort=label,map_id=m[0],scenario_id=m[1],track_id=m[2])
        for k,x in dct.items():t[k]=x[m]
        tables['paired_outcomes'].append(t)
    for name in ['A','B']:
        for ref in ['C0','H_A','A']:
            if ref in dct and ref!=name:tables['paired_delta'].append(pairs(dct[ref],dct[name],label,ref,name))
 for c,freq in [('dev',32),('audit',8)]:
    times={k:({0:Y0} if freq==32 else {}) for k in 'AB'}
    for r in range(freq,n+1,freq):
        cohort=c+'_'+str(r)
        dct={'C0':Y0} if c=='dev' else {}
        for k in 'AB':
            d=job/k/f'{r:03d}';p=d/(c+'.csv');x=ys(p);assert len(x)==(768 if c=='dev' else 384)
            assert sha(p)==rd(d/'done.json')['hashes'][p.name]
            assert np.bincount(list(x.values()),minlength=4).tolist()==rd(d/'round.json')['eval'][c]
            dct[k]=x;times[k][r]=x;tables['curve'].append(dict(cohort=c,arm=k,r=r,**counts(x.values())))
        paired(cohort,dct,r,c)
    for k,group in times.items():
        if not group:continue
        ids=sorted(next(iter(group.values())))
        def tab(u):return np.array([group[u][i] for i in ids])
        for j,r in enumerate(group):
            nodes=list(group)[:j+1];yy=np.stack([tab(u) for u in nodes]);ok=yy==0
            if not j:continue
            old=ok[0];prev=ok[-2];now=ok[-1]
            rows=dict(cohort=c,arm=k,r=r,first=nodes[0],prev=nodes[-2],n=len(ids),previous_success=prev.sum(),new=(now&~ok[:-1].any(0)).sum(),
                recovered=(now&~prev&ok[:-1].any(0)).sum(),lost=(~now&prev).sum(),to_collision=(prev&(yy[-1]==1)).sum(),
                to_offroad=(prev&(yy[-1]==2)).sum(),to_timeout=(prev&(yy[-1]==3)).sum(),preserved_all=ok.all(0).sum(),old_kept=(old&now).sum(),
                old_lost=(old&~now).sum(),additional=(~old&now).sum(),ever_new=(~old&ok.any(0)).sum())
            if j>=2:
                stable=ok[-3:].all(0)
                rows.update(stable3=stable.sum(),old_stable3=(old&stable).sum(),new_stable3=(~old&stable).sum())
            if j>=3:
                streak=ok[-4:-1].all(0)
                rows.update(previous3=streak.sum(),lost_after3=(streak&~now).sum(),lost_after3_acc=(streak&np.isin(yy[-1],[1,2])).sum())
            tables['stability'].append(rows)
        for m in ids:tables['sequence_'+c].append(dict(arm=k,map=m[0],scenario=m[1],track=m[2],**{'r'+str(j):group[j][m] for j in group}))
 if (final/'terminal.done').exists():
    assert n==128 and rd(final/'terminal.done')['lock']==sha(final/'lock.json')
    det=rd(final/'lock.json')
    for k in 'AB':assert det['files'][k]==sha(job/k/'128/actor.pt') and det['models'][k]==rd(job/k/'128/done.json')['version']
    for c,size in [('confirm',512),('replication',3072)]:
        dct={};views={}
        for k in (['C0','A','B'] if size==512 else ['C0','H_A','A','B']):
            tag=(('M_ema' if k=='C0' else 'H_A') if c=='replication' and k not in ('A','B') else k+'_'+c)
            p=final/(tag+'.csv');j=rd(p.with_suffix('.json'))
            assert sha(p)==j.get('output',j.get('sha'))
            x=ys(p);assert np.bincount(list(x.values()),minlength=4).tolist()==j['counts']
            assert len(x)==size and list(x)==list(map(key,read(I/(c+'_list.csv'))))
            dct[k]=x;views[k]=read(p)
            tables['curve'].append(dict(cohort=c,arm=k,r=128 if k in ('A','B') else '',**counts(x.values())))
        paired(c,dct,128,c)
        for i,m in enumerate(dct['C0']):
            t=dict(map_id=m[0],scenario_id=m[1],track_id=m[2])
            for k,records in views.items():
                x=records[i];assert key(x)==m;t[k]=dct[k][m];t[k+'_steps']=x.get('T',x.get('steps'))
            for name in ['initial_distance','bearing_deg','v0']:t[name]=views['C0'][i].get(name,'')
            tables['by_map_'+c].append(t)
        for a in ['A','B']:
            for old in range(4):
                f=[m for m,y in dct['C0'].items() if y==old]
                tables['origins'].append(dict(cohort=c,arm=a,parent_label=old,**counts([dct[a][m] for m in f])))
        for old in [True,False]:
            g=[m for m,y in dct['C0'].items() if (y==0)==old]
            cnt=Counter((dct['A'][m]==0,dct['B'][m]==0) for m in g)
            tables['overlap_endpoint'].append(dict(cohort=c,parent_success=old,n=len(g),both=cnt[True,True],A_only=cnt[True,False],B_only=cnt[False,True],neither=cnt[False,False]))
 for name,arr in tables.items():save(name,arr)
if __name__=='__main__':
 r=int(sys.argv[1]) if len(sys.argv)>1 else 128
 rollouts(r);shadows(r)